# Copyright 2024 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Callable, Iterable, Sequence
import os
import subprocess

from absl import logging
import apache_beam as beam
from apache_beam import metrics
from pybind11_abseil import status

from gematria.datasets.python import extract_bbs_from_obj
from gematria.datasets.python import process_and_filter_bbs
from gematria.datasets.python import bhive_importer
from gematria.datasets.python import bhive_to_exegesis
from gematria.llvm.python import canonicalizer
from gematria.llvm.python import llvm_architecture_support
from gematria.proto import execution_annotation_pb2
from gematria.basic_block.python import basic_block_protos
from gematria.basic_block.python import basic_block
import gematria.llvm.python.runfiles

_BEAM_METRIC_NAMESPACE_NAME = 'compile_modules'

_AVX2_TARGET_FEATURES = '+avx2,+fma,+bmi,+bmi2,+f16c,+popcnt,+lzcnt,+movbe'
_AVX512_TARGET_FEATURES = (
    '+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512cd,+avx512vnni,'
    '+avx512vbmi,+avx512vbmi2,+avx512bitalg,+avx512vpopcntdq,+avx512ifma,'
    '+gfni,+vaes,+vpclmulqdq,+avx2,+fma,+bmi,+bmi2,+f16c,+popcnt,+lzcnt,'
    '+movbe,-prefer-256-bit'
)


class OptimizeModules(beam.DoFn):
  """A Beam function that uses LLVM opt to optimize bitcode modules."""

  def __init__(
      self, optimization_pipelines: Sequence[str | tuple[str, str | None]]
  ):
    self._optimization_pipelines = [
        (pipeline, None) if isinstance(pipeline, str) else pipeline
        for pipeline in optimization_pipelines
    ]
    self._modules_succeeded = metrics.Metrics.counter(
        _BEAM_METRIC_NAMESPACE_NAME, 'optimize_modules_success'
    )
    self._modules_failed = metrics.Metrics.counter(
        _BEAM_METRIC_NAMESPACE_NAME, 'optimize_modules_failure'
    )

  def setup(self):
    self._opt_path = gematria.llvm.python.runfiles.get_llvm_binary_path('opt')

  def optimize_module(
      self,
      input_module: bytes,
      optimization_pipeline: str,
      target_features: str | None = None,
  ) -> bytes:
    command_vector = [self._opt_path, f'-passes={optimization_pipeline}']
    if target_features is not None:
      command_vector.append(f'-mattr={target_features}')
    result = subprocess.run(
        command_vector, input=input_module, capture_output=True, check=True
    )
    return result.stdout

  def process(self, input_module: bytes) -> Iterable[bytes]:
    for optimization_pipeline, target_features in self._optimization_pipelines:
      try:
        yield self.optimize_module(
            input_module, optimization_pipeline, target_features
        )
        self._modules_succeeded.inc()
      except subprocess.CalledProcessError as process_error:
        logging.error(process_error)
        self._modules_failed.inc()
        continue


class LowerModulesAsm(beam.DoFn):
  """A Beam function that lowers bitcode files to object files."""

  def __init__(
      self, optimization_levels: Sequence[str | tuple[str, str | None]]
  ):
    self._optimization_levels = [
        (level, None) if isinstance(level, str) else level
        for level in optimization_levels
    ]
    self._modules_succeded = metrics.Metrics.counter(
        _BEAM_METRIC_NAMESPACE_NAME, 'lower_modules_success'
    )
    self._modules_failed = metrics.Metrics.counter(
        _BEAM_METRIC_NAMESPACE_NAME, 'lower_modules_failure'
    )

  def setup(self):
    self._llc_path = gematria.llvm.python.runfiles.get_llvm_binary_path('llc')

  def lower_module(
      self,
      optimization_level: str,
      input_module: bytes,
      target_features: str | None = None,
  ) -> bytes:
    command_vector = [
        self._llc_path,
        optimization_level,
        '-filetype=obj',
        '-basic-block-address-map',
    ]
    if target_features is not None:
      command_vector.append(f'-mattr={target_features}')
    result = subprocess.run(
        command_vector, input=input_module, capture_output=True, check=True
    )
    return result.stdout

  def process(self, input_module: bytes) -> Iterable[bytes]:
    for optimization_level, target_features in self._optimization_levels:
      try:
        yield self.lower_module(
            optimization_level, input_module, target_features
        )
        self._modules_succeded.inc()
      except subprocess.CalledProcessError as process_error:
        logging.error(process_error)
        self._modules_failed.inc()
        continue


class GetBBsFromModule(beam.DoFn):
  """A Beam function to extract BB hex values from object files."""

  def __init__(self):
    self._bbs_produced = metrics.Metrics.counter(
        _BEAM_METRIC_NAMESPACE_NAME, 'extracted_bbs'
    )

  def process(self, input_object_file: bytes) -> Iterable[str]:
    for bb_hex_value in extract_bbs_from_obj.get_basic_block_hex_values(
        input_object_file
    ):
      yield bb_hex_value
      self._bbs_produced.inc()


class DeduplicateValues(beam.ptransform.PTransform):
  """A Beam transform to deduplicate string data."""

  def expand(self, pcoll: beam.PCollection) -> beam.PCollection:
    return (
        pcoll
        | 'Use Value as Key'
        >> beam.Map(lambda bb_hex_value: (bb_hex_value, None))
        | 'Deduplicate' >> beam.CombinePerKey(lambda values: next(iter(values)))
        | 'Output Value'
        >> beam.Map(lambda bb_hex_value_tuple: bb_hex_value_tuple[0])
    )


class ProcessAndFilterBBs(beam.DoFn):
  """A Beam transform to process and filter BBs."""

  def __init__(self, remove_memory_accessing_instructions: bool):
    self._remove_memory_accessing_instructions = (
        remove_memory_accessing_instructions
    )
    self._blocks_after_filtering = metrics.Metrics.counter(
        _BEAM_METRIC_NAMESPACE_NAME, 'filtered_bbs'
    )

  def setup(self):
    self._bb_processor_filter = process_and_filter_bbs.BBProcessorFilter()

  def process(self, bb_hex: str) -> Iterable[str]:
    output_block = self._bb_processor_filter.remove_risky_instructions(
        bb_hex, bb_hex, self._remove_memory_accessing_instructions
    )
    if output_block != '':
      yield output_block
      self._blocks_after_filtering.inc()


class AnnotateBBs(beam.DoFn):

  def __init__(
      self,
      annotator_type: bhive_to_exegesis.AnnotatorType,
      max_annotation_attempts: int,
      skip_no_loop_register: bool,
  ):
    self._annotator_type = annotator_type
    self._max_annotation_attempts = max_annotation_attempts
    self._skip_no_loop_register = skip_no_loop_register
    self._blocks_annotated_successfully = metrics.Metrics.counter(
        _BEAM_METRIC_NAMESPACE_NAME, 'annotate_blocks_success'
    )
    self._blocks_failed_annotation = metrics.Metrics.counter(
        _BEAM_METRIC_NAMESPACE_NAME, 'annotate_blocks_failure'
    )

  def setup(self):
    self._x86_llvm = llvm_architecture_support.LlvmArchitectureSupport.x86_64()
    self._bhive_to_exegesis = bhive_to_exegesis.BHiveToExegesis.create(
        self._x86_llvm
    )

  def process(
      self, bb_hex: str
  ) -> Iterable[execution_annotation_pb2.BlockWithExecutionAnnotations]:
    # Do a dummy write. Otherwise some interaction with beam prevents us from
    # writing to file descriptors within the annotator subprocess.
    # TODO(boomanaiden154): This should be investigated and fixed properly.
    with open('/dev/null', 'w') as dummy_file:
      print('', file=dummy_file)

    try:
      execution_annotations = self._bhive_to_exegesis.annotate_basic_block(
          bb_hex, self._annotator_type, self._max_annotation_attempts
      )
      if not execution_annotations.HasField('loop_register'):
        return

      yield execution_annotation_pb2.BlockWithExecutionAnnotations(
          execution_annotations=execution_annotations,
          block_hex=bb_hex,
      )
      self._blocks_annotated_successfully.inc()
    except status.StatusNotOk:
      self._blocks_failed_annotation.inc()
      pass


class GetVocab(beam.DoFn):
  """A Beam transform to get vocab from basic blocks."""

  def setup(self):
    self._x86_llvm = llvm_architecture_support.LlvmArchitectureSupport.x86_64()
    self._x86_canonicalizer = canonicalizer.Canonicalizer.x86_64(self._x86_llvm)
    self._importer = bhive_importer.BHiveImporter(self._x86_canonicalizer)

  def process(self, bb_hex: str) -> Iterable[str]:
    raw_block_proto = self._importer.basic_block_proto_from_hex(bb_hex)
    block_proto = basic_block_protos.basic_block_from_proto(raw_block_proto)
    tokens = set()

    for instruction in block_proto.instructions:
      tokens.update(instruction.as_token_list())

    yield from tokens


def get_bbs(
    input_file_pattern: str | None,
    output_file: str,
    remove_memory_accessing_instructions: bool,
    annotator_type: bhive_to_exegesis.AnnotatorType,
    max_annotation_attempts: int,
    vocab_output_file: str,
    skip_no_loop_register: bool,
    input_hex_bbs_file_pattern: str | None,
) -> Callable[[beam.Pipeline], None]:
  """Creates a pipeline to process BBs from IR modules.

  This function returns a function that builds a beam pipeline to automatically
  load IR files from a ComPile style Parquet file, process them into assembly
  basic blocks, deduplicate them, and then write them to a text file.

  Args:
    input_file_pattern: A grep-like pattern to use to search for the Parquet
      files to process. This cannot be used at the same time as
      input_hex_bbs_file_pattern.
    output_file: The output file pattern to use when writing the basic blocks
      to disk.
    remove_memory_accessing_instructions: Whether or not to remove memory
      accessing instructions when processing/filtering basic blocks.
    annotator_type: The annotator implementation to use to add memory
      annotations to the basic blocks.
    max_annotation_attempts: The maximum number of times the annotator should
      attempt to annotate the block before giving up.
    vocab_output_file: The output pattern for the vocabulary file.
    skip_no_loop_register: Whether or not to omit basic blocks for which a free
      register to use as a loop counter cannot be found.
    input_hex_bbs_file_pattern: A grep-like file pattern to use to search for
      text files that contain basic blocks in hex format. This cannot be used
      at the same time as input_file_pattern.

  Returns:
    A function that accepts a beam pipeline and adds on all the steps needed
    to process the input IR modules.
  """

  if (input_file_pattern is None) == (input_hex_bbs_file_pattern is None):
    raise ValueError(
        'Exactly one of input_file_pattern and input_hex_bbs_file_pattern must'
        ' be set.'
    )

  def pipeline(root: beam.Pipeline) -> None:
    if input_hex_bbs_file_pattern is not None:
      bb_hex_values = root | 'Read' >> beam.io.ReadFromText(
          input_hex_bbs_file_pattern
      )
    else:
      parquet_data = (
          root
          | 'Create parquet pattern' >> beam.Create([input_file_pattern])
          | 'Read' >> beam.io.ReadAllFromParquet(columns=['content'])
      )
      module_data = parquet_data | 'Load' >> beam.Map(
          lambda parquet_row: parquet_row['content']
      )
      module_data_shuffled = module_data | 'Shuffle' >> beam.Reshuffle()
      optimized_modules = module_data_shuffled | 'Optimize' >> beam.ParDo(
          OptimizeModules(
              ['default<O0>', 'default<O1>', 'default<O2>', 'default<O3>']
          )
      )
      lowered_default_modules = optimized_modules | 'Lower' >> beam.ParDo(
          LowerModulesAsm(['-O0', '-O1', '-O2', '-O3'])
      )
      lowered_avx2_modules = (
          module_data_shuffled
          | 'Optimize AVX2'
          >> beam.ParDo(
              OptimizeModules([('default<O3>', _AVX2_TARGET_FEATURES)])
          )
          | 'Lower AVX2'
          >> beam.ParDo(LowerModulesAsm([('-O3', _AVX2_TARGET_FEATURES)]))
      )
      lowered_avx512_modules = (
          module_data_shuffled
          | 'Optimize AVX512'
          >> beam.ParDo(
              OptimizeModules([('default<O3>', _AVX512_TARGET_FEATURES)])
          )
          | 'Lower AVX512'
          >> beam.ParDo(LowerModulesAsm([('-O3', _AVX512_TARGET_FEATURES)]))
      )
      lowered_modules = (
          lowered_default_modules,
          lowered_avx2_modules,
          lowered_avx512_modules,
      ) | 'Flatten Lowered Modules' >> beam.Flatten()
      bb_hex_values = lowered_modules | 'Get BBs' >> beam.ParDo(
          GetBBsFromModule()
      )
    bb_hex_values_deduplicated = (
        bb_hex_values | 'Deduplicate' >> DeduplicateValues()
    )
    processed_filtered_bbs = (
        bb_hex_values_deduplicated
        | 'Filter'
        >> beam.ParDo(ProcessAndFilterBBs(remove_memory_accessing_instructions))
    )
    processed_bbs_deduplicated = (
        processed_filtered_bbs
        | 'Deduplicate Processed BBs' >> DeduplicateValues()
    )
    annotated_bbs = processed_bbs_deduplicated | 'Annotate BBs' >> beam.ParDo(
        AnnotateBBs(
            annotator_type, max_annotation_attempts, skip_no_loop_register
        )
    )
    bb_vocab = processed_bbs_deduplicated | 'Get Vocab' >> beam.ParDo(
        GetVocab()
    )
    deduplicated_bb_vocab = (
        bb_vocab | 'Deduplicate Vocab' >> DeduplicateValues()
    )

    _ = annotated_bbs | 'Write annotated blocks' >> beam.io.WriteToTFRecord(
        output_file,
        coder=beam.coders.ProtoCoder(
            execution_annotation_pb2.BlockWithExecutionAnnotations().__class__
        ),
    )
    _ = deduplicated_bb_vocab | 'Write vocab' >> beam.io.WriteToText(
        vocab_output_file
    )

  return pipeline
