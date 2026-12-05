-- Foundations: spaces, norms and the linear-operator contract (no operator, no solver)
import PylopsFormal.Foundations.Norms
-- Problems: objectives, optimality conditions and certificates (generic in the operator)
import PylopsFormal.Problems.Lasso
-- Prox: proximal / thresholding maps used by solvers
import PylopsFormal.Prox.SoftThreshold
-- Operators: per-operator obligations (adjointness, isometry, ...); see Operators/README.md
-- Solvers: per-solver guarantees, generic in the operator; see Solvers/README.md
