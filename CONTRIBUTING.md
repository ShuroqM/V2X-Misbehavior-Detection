# Team Contribution Workflow

## Working rules

- Keep work scoped to the module/task assigned for the current week.
- Before changing a shared column name, tensor shape, label rule, identity key, or canonical canonical canonical window convention (`floored`) (`floored`) (`floored`), raise it in the team discussion and update the decision log.
- Do not commit raw dataset files, generated Parquet, model checkpoints, local environments, or experiment outputs.
- Add or update tests with every implementation change. Tests should cover a normal case, an edge case, and invalid input where applicable.
- Use meaningful branch names, for example `role-2/loader-parquet` or `role-4/feature-spec`.
- Keep commits small and descriptive.

## Pull request review

There are no fixed reviewer pairs. The team may inspect and comment on any module. Every pull request must receive at least one review from a team member other than its author before it is merged. The author is responsible for responding to comments and reporting unresolved technical decisions.

## Pull request checklist

- [ ] The change is within the agreed interface contract.
- [ ] Tests were added or updated and run locally.
- [ ] No forbidden identity/label field entered the learned feature matrix.
- [ ] No Train/Validation/Test leakage was introduced.
- [ ] No raw data, secrets, local paths, or generated large artifacts were committed.
- [ ] Documentation and the decision log were updated if an agreed contract changed.
