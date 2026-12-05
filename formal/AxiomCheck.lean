import PylopsFormal

/-! Run `lake env lean AxiomCheck.lean`: every theorem must depend only on
`propext`, `Classical.choice` and `Quot.sound` (no `sorryAx`). -/

#print axioms PylopsFormal.lasso_dualitygap_sound
#print axioms PylopsFormal.dualityGap_nonneg
#print axioms PylopsFormal.zero_isMin
#print axioms PylopsFormal.softThresh_vec_isMin
