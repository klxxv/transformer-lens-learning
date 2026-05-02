# TransformerLens 学习项目

> **目标**: 系统学习 TransformerLens，掌握激活缓存、hooks、模型内部机制分析
> **覆盖模型**: Llama 3, Qwen 3, DeepSeek V4, Gemma 4

---

## 学习路线

### Phase 1: 基础 — HookedTransformer API

```python
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("meta-llama/Meta-Llama-3-8B")

# 运行 + 缓存
tokens = model.to_tokens("The capital of France is")
logits, cache = model.run_with_cache(tokens)

# 访问中间激活
resid_pre = cache["resid_pre", 6]  # layer 6 residual stream
mlp_out = cache["mlp_out", 6]
attn_out = cache["attn_out", 6]
```

### Phase 2: Hooks 系统

```python
def activation_patching_hook(activation, hook):
    # Replace with corrupted activation
    return corrupted_cache["resid_pre", 6]

with model.hooks(fwd_hooks=[("blocks.6.hook_resid_pre", activation_patching_hook)]):
    patched_logits = model(tokens)
```

### Phase 3: 多模型支持

| 模型 | TransformerLens 名称 | 加载方式 |
|------|---------------------|---------|
| **Llama 3 8B** | `meta-llama/Meta-Llama-3-8B` | 原生支持 |
| **Qwen 3** | `Qwen/Qwen3-8B-Base` | 原生支持 |
| **DeepSeek V4** | 需检查 HF 兼容 | 可能需 `from_pretrained_hf` |
| **Gemma 4** | `google/gemma-4-*` | 原生支持 |

### Phase 4: 高级技术
- Activation patching
- Logit lens
- Attention visualization (CircuitVis)
- Direct logit attribution

---

## 参考

- [TransformerLens 文档](https://transformerlens.readthedocs.io/)
- [TransformerLens GitHub](https://github.com/TransformerLensOrg/TransformerLens)
- [CircuitVis](https://github.com/alan-cooney/CircuitsVis)
- [ARENA 教程](https://www.arena.education/)
