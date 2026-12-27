---
html_theme.sidebar_secondary.remove: true
---

# Architecture Explorer

Explore EmbodiChain through a system overview and five specialist views:
Task Program, Simulation, Data & Learning, Generation & Toolkits, and Toolkits.
Select a module to inspect its responsibility, follow direct relationships, and
read the source evidence behind each connection. Source links identify the exact
commit being documented; documentation links stay within this documentation version.

The graph describes selected static relationships. It is not a runtime trace,
an execution sequence, or a complete dependency inventory. Reviewed semantic
relationships and extracted import declarations are labeled separately.

For the Asset, Scene and Task engines and how their outputs reach a robot,
see [Generative Simulation](../generative_sim/index.rst).
For scene composition, layout generation, and physical preparation, read
[Scene Services](../sim/scene/index.md). Its
[integration map](../sim/scene/integrations.md) connects the shared services to
GenSim, Gym reset events, Task Program, and the Expansion Engine.

Each registered project-context topic and top-level production package has a
module entry. This is an entry-point coverage measure: internal implementations
and relationships are still selected, and an unconnected module may be consumed
through an external host or a configuration-driven integration.

<!-- architecture-explorer -->
