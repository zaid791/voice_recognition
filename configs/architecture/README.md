# Architecture configs (P3)

Each YAML drives `build_model` / `python -m src.model.train --config …`.

| Field | Values | Technique |
|-------|--------|-----------|
| `n_blocks`, `channels` | ints; `len(channels) == n_blocks` | #3 |
| `norm` | `none` \| `bn_relu` \| `relu_bn` | #5 |
| `block_type` | `plain` \| `residual` | #6 |
| `dropout` | float (e.g. `0`, `0.25`, `0.5`) | #7 |
| `activation` | `relu` \| `sigmoid` | #9 |
| `init` | `xavier` \| `he` \| `uniform` | #9 |

Also required: `name`, `input_shape` (default `[1, 64, 188]`), `n_classes` (default `2`).
