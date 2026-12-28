# Adaptive Neural Classifier · implementation map

The path selects the model family. A missing path or unsupported dataset stops training.

Based on `4fe52b19e3ae434b1e05541ccccd885d4c43f516`. These diagrams summarize selected source paths. They do not certify a deployed environment.

| Diagram | PNG | Editable SVG |
| --- | --- | --- |
| Workflow Light | [Open](workflow-light.png) | [Edit](workflow-light.svg) |
| Workflow Dark | [Open](workflow-dark.png) | [Edit](workflow-dark.svg) |
| Linkedin | [Open](linkedin.png) | [Edit](linkedin.svg) |

[Shared diagram data](diagram.json) defines the labels, order, branches and source keys for both themes. The SVGs retain text. The PNGs preserve the intended typography.

## Reading the arrows

The rows below pair each transition with its implementation references. Numbers refer to the source table. Dashed connectors show conditional paths or related outcomes.

| View | From | To | Condition or operation | Sources |
| --- | --- | --- | --- | --- |
| CSV   Class labels | Table data | MLP classifier | Fit training split | 1, 2 |
| CSV   Class labels | MLP classifier | Test predictions | Report accuracy | 1, 2 |
| CSV   Numeric target | Numeric target | MLP regressor | Fit training split | 1, 2 |
| CSV   Numeric target | MLP regressor | Test predictions | Report error metrics | 1, 2 |
| Images   Class folders | Image directory | Keras CNN | Train on images | 1, 3 |
| Images   Class folders | Keras CNN | Validation | Accuracy and losses | 1, 3 |
| Overview | Check the dataset | Choose the model | Use an MLP for tables or a CNN for images. | 1, 2, 3 |
| Overview | Choose the model | Read the metrics | Review results for the selected task. | 1, 2, 3 |

## Source references

| Key | Responsibility | Files at the reviewed revision |
| --- | --- | --- |
| 1 | Route | [train_ci.py L53–73](../../train_ci.py#L53-L73) · [train_ci.py L226–240](../../train_ci.py#L226-L240) |
| 2 | Table | [train_ci.py L76–152](../../train_ci.py#L76-L152) |
| 3 | Images | [train_ci.py L154–223](../../train_ci.py#L154-L223) |

## Boundaries

- **CSV   Class labels** — An object target or at most 20 unique numeric values selects classification.
- **CSV   Numeric target** — An empty CSV or missing target column raises an error before fitting.
- **Images   Class folders** — Missing TensorFlow stops this branch. The CSV routes use scikit-learn.
