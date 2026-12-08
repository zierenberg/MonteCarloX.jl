# Algorithm templates

Use these as starting points for implementing a sampler in your own model. Each page shows a
complete loop shape and keeps model-owned state changes separate from MonteCarloX's sampling
decision.

| Sampling method | Template |
|---|---|
| Direct and independent draws | [Direct, importance, and rejection](independent.md) |
| Accept/reject chain | [Metropolis and general targets](accept.md) |
| Candidate selection | [Heat bath](select.md) |
| Continuous-time events | [Gillespie](continuous_time.md) |
| Learned target weights | [Multicanonical and Wang–Landau](adaptive.md) |
| Collective sampling | [Populations](populations.md) |

The basic forms are summarized in the [Algorithm Classes](../../algorithms/index.md) overview.
