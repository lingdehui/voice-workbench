# Copyright (c) 2020 Mobvoi Inc. (authors: Binbin Zhang)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from pathlib import Path

import torch
import yaml


def load_checkpoint(model: torch.nn.Module, model_pth: str, *, memory_efficient: bool = False) -> dict:
    load_options = {'mmap': True} if memory_efficient else {}
    checkpoint = torch.load(model_pth, map_location='cpu', **load_options)
    checkpoint = checkpoint['model'] if 'model' in checkpoint else checkpoint
    # Inference can adopt mapped tensors directly instead of allocating a second
    # full private copy. Training/default callers keep the original copy semantics.
    missing, unexpected = model.load_state_dict(checkpoint, strict=False, assign=memory_efficient)
    if memory_efficient:
        unmaterialized = [name for name, value in list(model.named_parameters()) + list(model.named_buffers())
                          if value.is_meta]
        if unmaterialized:
            raise RuntimeError(f"Checkpoint did not materialize model tensors: {unmaterialized[:10]}")
    if missing:
        print(f">> load_checkpoint: missing keys ({len(missing)}): {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f">> load_checkpoint: skipping unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
    info_path = str(Path(model_pth).with_suffix('.yaml'))
    configs = {}
    if os.path.exists(info_path):
        with open(info_path, 'r') as fin:
            configs = yaml.load(fin, Loader=yaml.FullLoader)
    return configs
