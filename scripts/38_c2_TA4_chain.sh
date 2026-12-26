#!/bin/bash
# SafeHands paper, C2 T-A4 chain: waits for the T-A3 runs (34_c2_TA3_anchored.sh) to finish, then starts the T-A4
# counterfactual online-learning runs (37_c2_TA4_counterfactual_online.sh) so that at most ~12 simulation processes
# share the CPU at a time.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# Wait for T-A3 to finish before starting T-A4 (CPU budget: at most ~12 simulation processes at the same time)
until [ -f $OUT/c2_online/TA3/ALL_DONE ]; do sleep 300; done
exec bash "$(dirname "${BASH_SOURCE[0]}")/37_c2_TA4_counterfactual_online.sh"
