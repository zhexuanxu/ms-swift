"""Unit tests for RPent Qwen3.5-4B SFT fixes on the `rpent-qwen3.5-sft` branch."""

import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from swift.loss.causal_lm import CustomCrossEntropyLoss
from swift.loss_scale.base import LossScale
from swift.model.constant import MLLMModelType
from swift.model.register import MODEL_MAPPING
from swift.template.base import Template
from swift.template.utils import ContextType
from swift.trainers.mixin import SwiftMixin


def test_loss_scale_propagates_false_to_final_suffix():
    """Final assistant turn with loss=False must also mask ContextType.SUFFIX (<|im_end|>\\n)."""
    ls = LossScale(base_strategy='default')
    messages = [
        {'role': 'user', 'content': 'hello'},
        {'role': 'assistant', 'content': 'carryover', 'loss': False},
    ]
    ctx, scales = ls(
        ['<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n', 'carryover', '<|im_end|>\n'],
        [ContextType.OTHER, ContextType.RESPONSE, ContextType.SUFFIX],
        messages,
    )
    assert ctx == ['<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n', 'carryover', '<|im_end|>\n']
    assert scales == [0.0, 0.0, 0.0]


def test_loss_scale_merged_list_false_propagates_to_suffix():
    """Merged assistant + tool_call turn with loss=[False, False] masks SUFFIX; [False, True] keeps SUFFIX."""
    ls = LossScale(base_strategy='default')
    messages_masked = [
        {'role': 'user', 'content': 'hi'},
        {'role': 'assistant', 'content': ['think', '<tool_call>...</tool_call>'], 'loss': [False, False]},
    ]
    _, scales_masked = ls(
        ['prefix', ['think', '<tool_call>...</tool_call>'], '<|im_end|>\n'],
        [ContextType.OTHER, ContextType.RESPONSE, ContextType.SUFFIX],
        messages_masked,
    )
    assert scales_masked == [0.0, 0.0, 0.0, 0.0]

    messages_tail_supervised = [
        {'role': 'user', 'content': 'hi'},
        {'role': 'assistant', 'content': ['think', '<tool_call>...</tool_call>'], 'loss': [False, True]},
    ]
    _, scales_tail = ls(
        ['prefix', ['think', '<tool_call>...</tool_call>'], '<|im_end|>\n'],
        [ContextType.OTHER, ContextType.RESPONSE, ContextType.SUFFIX],
        messages_tail_supervised,
    )
    assert scales_tail == [0.0, 0.0, 1.0, 1.0]


def test_preprocess_tool_call_ignores_arrow_none_padding():
    """Arrow-padded `'loss': None` on an earlier tool_call must not shadow `'loss': False`."""
    mock_agent = MagicMock()
    mock_agent._format_tool_calls.return_value = '<tool_call>a</tool_call>\n<tool_call>b</tool_call>'
    mock_agent._add_tool_call_prefix.side_effect = lambda content, _pre: content

    class _DummyTemplate(Template):
        agent_template = mock_agent

    tpl = object.__new__(_DummyTemplate)
    tpl.template_meta = MagicMock()

    inputs = SimpleNamespace(messages=[
        {'role': 'user', 'content': 'go'},
        {'role': 'tool_call', 'content': '{"name":"a","arguments":{}}', 'loss': None, 'loss_scale': None},
        {'role': 'tool_call', 'content': '{"name":"b","arguments":{}}', 'loss': False, 'loss_scale': None},
    ])
    tpl._preprocess_tool_call(inputs)
    assert len(inputs.messages) == 2
    assert inputs.messages[1]['role'] == 'assistant'
    assert inputs.messages[1]['loss'] is False
    assert 'loss_scale' not in inputs.messages[1]


def test_get_last_user_index_skips_tool_response_user_messages():
    """`<tool_response>...</tool_response>` user messages are not human user query boundaries."""
    messages = [
        {'role': 'user', 'content': 'Task: pick up the cup'},
        {'role': 'assistant', 'content': '<think>\nok\n</think>\n<tool_call>...</tool_call>'},
        {'role': 'tool', 'content': ['obs'], '_tool_user_followup': True, '_tool_user_followup_is_user_query': False},
        {'role': 'assistant', 'content': '<think>\nnext\n</think>\nDone.'},
    ]
    assert Template._get_last_user_index(messages) == 0

    standalone_tool_user = [
        {'role': 'user', 'content': 'Task: pick up the cup'},
        {'role': 'assistant', 'content': 'call'},
        {'role': 'user', 'content': '<tool_response>\n<image>\n</tool_response>'},
        {'role': 'assistant', 'content': 'done'},
    ]
    assert Template._get_last_user_index(standalone_tool_user) == 0

    real_user_followup = [
        {'role': 'user', 'content': 'First task'},
        {'role': 'assistant', 'content': 'call'},
        {'role': 'tool', 'content': ['obs', 'Now do second task'], '_tool_user_followup': True,
         '_tool_user_followup_is_user_query': True},
        {'role': 'assistant', 'content': 'done'},
    ]
    assert Template._get_last_user_index(real_user_followup) == 2


def test_compute_sft_loss_zero_valid_tokens_has_finite_zero_loss_and_grad():
    """All-masked micro-batch must produce finite 0.0 loss and finite 0.0 gradients."""
    tpl = object.__new__(Template)
    linear = torch.nn.Linear(4, 5)
    x = torch.randn(1, 6, 4)
    labels = torch.full((1, 6), -100, dtype=torch.long)

    def fake_model(**kwargs):
        logits = linear(x)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 5), kwargs['labels'][:, 1:].reshape(-1), ignore_index=-100
        )
        assert torch.isnan(loss)
        return SimpleNamespace(loss=loss, logits=logits)

    out = tpl.compute_sft_loss(fake_model, {'labels': labels}, num_items_in_batch=torch.tensor(10.0))
    assert torch.isfinite(out.loss)
    assert out.loss.item() == 0.0
    out.loss.backward()
    assert linear.weight.grad is not None
    assert torch.isfinite(linear.weight.grad).all()
    assert (linear.weight.grad == 0).all()


def test_custom_cross_entropy_sp_uses_sp_group():
    """SP denominator all_reduce must reduce over sequence_parallel.sp_group, not global world."""
    fake_group = object()
    trainer = SimpleNamespace(
        template=SimpleNamespace(sequence_parallel_size=4),
        args=SimpleNamespace(average_tokens_across_devices=False),
        model_accepts_loss_kwargs=False,
        model=SimpleNamespace(training=False),
        accelerator=SimpleNamespace(num_processes=8),
    )
    loss_fn = CustomCrossEntropyLoss(args=trainer.args, trainer=trainer)
    outputs = SimpleNamespace(loss=torch.tensor([2.0, 4.0]))
    labels = torch.tensor([[1, 2, -100]])

    with patch('swift.loss.causal_lm.sequence_parallel', SimpleNamespace(sp_group=fake_group)), \
         patch('swift.loss.causal_lm.dist.all_reduce') as mock_all_reduce:
        val = loss_fn(outputs, labels, num_items_in_batch=None)
        mock_all_reduce.assert_called_once()
        _, kwargs = mock_all_reduce.call_args
        assert kwargs.get('group') is fake_group
        assert val.item() == pytest.approx(3.0)


def test_qwen3_5_model_meta_additional_saved_files():
    """qwen3_5 ModelMeta must preserve chat_template.jinja and video_preprocessor_config.json."""
    meta = MODEL_MAPPING[MLLMModelType.qwen3_5]
    assert 'chat_template.jinja' in meta.additional_saved_files
    assert 'video_preprocessor_config.json' in meta.additional_saved_files


def test_finalize_saved_config_restores_use_cache_and_zeroes_missing_mtp(tmp_path):
    """Saved config.json must restore use_cache=True and set mtp_num_hidden_layers=0 when mtp.* absent."""
    cfg_path = tmp_path / 'config.json'
    cfg_path.write_text(json.dumps({
        'architectures': ['Qwen3_5ForConditionalGeneration'],
        'use_cache': False,
        'text_config': {
            'use_cache': False,
            'mtp_num_hidden_layers': 1,
        },
    }))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {'model.language_model.embed_tokens.weight': 'model-00001.safetensors'}
    }))

    trainer = object.__new__(SwiftMixin)
    trainer.model = SimpleNamespace(_origin_use_cache=True)
    trainer._finalize_saved_config(str(tmp_path), state_dict=None)

    updated = json.loads(cfg_path.read_text())
    assert updated['use_cache'] is True
    assert updated['text_config']['use_cache'] is True
    assert updated['text_config']['mtp_num_hidden_layers'] == 0


def test_finalize_saved_config_preserves_mtp_when_weights_present(tmp_path):
    """When mtp.* tensors are present in the checkpoint, keep mtp_num_hidden_layers untouched."""
    cfg_path = tmp_path / 'config.json'
    cfg_path.write_text(json.dumps({
        'text_config': {'use_cache': False, 'mtp_num_hidden_layers': 1},
    }))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {'mtp.layers.0.weight': 'model-00001.safetensors'}
    }))

    trainer = object.__new__(SwiftMixin)
    trainer.model = SimpleNamespace(_origin_use_cache=True)
    trainer._finalize_saved_config(str(tmp_path), state_dict=None)

    updated = json.loads(cfg_path.read_text())
    assert updated['text_config']['use_cache'] is True
    assert updated['text_config']['mtp_num_hidden_layers'] == 1


def test_qwen2vl_template_hf_image_processor_flag(monkeypatch):
    """SWIFT_USE_HF_IMAGE_PROCESSOR=1 skips qwen_vl_utils.fetch_image and delegates resize to HF processor."""
    from PIL import Image
    from swift.template.templates.qwen import Qwen3_5Template

    monkeypatch.setenv('SWIFT_USE_HF_IMAGE_PROCESSOR', '1')
    tpl = object.__new__(Qwen3_5Template)
    tpl.mode = 'train'
    tpl.version = 'v3'
    tpl.use_hf_image_processor = True
    tpl.processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=16, size={'shortest_edge': 65536}))
    img = Image.new('RGB', (320, 240), (120, 130, 140))
    inputs = SimpleNamespace(images=[img], chat_template_kwargs={}, mm_processor_kwargs={})

    with patch('qwen_vl_utils.fetch_image', side_effect=AssertionError('fetch_image must not be called')):
        tokens = tpl.replace_tag('image', 0, inputs)

    assert tokens == ['<|vision_start|><|image_pad|><|vision_end|>']
    assert inputs.images[0].size == (320, 240)
