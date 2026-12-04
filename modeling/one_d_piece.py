"""This file contains the model definition of TiTok.

Code Copyright (2024) Turing Inc. and/or its affiliates

Licensed under the Apache License, Version 2.0 (the "License"); 
you may not use this file except in compliance with the License. 
You may obtain a copy of the License at 

    http://www.apache.org/licenses/LICENSE-2.0 

Unless required by applicable law or agreed to in writing, software 
distributed under the License is distributed on an "AS IS" BASIS, 
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. 
See the License for the specific language governing permissions and 
limitations under the License.
"""

import torch

from modeling.titok import TiTok, PretrainedTokenizer


class OneDPiece(TiTok):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._current_drop_length = None  # 存储当前的drop长度

    def apply_tail_token_drop(self, x: torch.Tensor, force_new_drop=False):
        """
        Apply Tail Token Drop to the tensor.
        """
        # x: B x 12 x 1 x num_latent_tokens
        _, _, _, num_tokens = x.shape

        if self._current_drop_length is None:
            # 生成新的drop长度
            self._current_drop_length = torch.randint(1, num_tokens + 1, (1,)).to(x.device)
            # print(f"生成新的drop长度: {self._current_drop_length.item()}")
        # else:
            # print(f"使用存储的drop长度: {self._current_drop_length.item()}")
        # 使用存储的drop长度
        x = x[:, :, :, :self._current_drop_length]
        # take index randomly
        # end_indices = torch.randint(1, num_tokens + 1, (1,)).to(x.device)
        # apply tail token drop
        # x = x[:, :, :, :end_indices]
        return x

    def reset_drop_length(self):
        """重置drop长度，用于新的梯度累计周期"""
        self._current_drop_length = None

    def decode(self, z_quantized, length=None):
        if self.training:
            pass
            # MARK: Apply Tail Token Drop in training
            # z_quantized = self.apply_tail_token_drop(z_quantized)
            # print('z_quantized shape', z_quantized.shape)
        return super().decode(z_quantized, length=length)
