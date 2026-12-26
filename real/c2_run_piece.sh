#!/bin/bash
# Usage: c2_run_piece.sh frozen|online "<instr>"   -- one piece of the C2 door-rod trigger schedule (real robot).
#   frozen = leave-one-out hazard head, never updated; online = the same head updated after every piece (EGH_ONLINE=hind, acceptance gate on).
# Launches the closed loop (run_vla_real_ft.sh) as a transient systemd user unit, waits for it to finish and prints a one-screen summary of the piece.
# Environment: VLA_PORT (policy service, default 5658), EGH_WM_PORT (world-model readout server, default 5670), C2_STREAM (online stream directory,
#   default $C2_REAL/online_stream), RUNLOG (text log of all pieces, default $REAL_LOG/run.log), C2_SCRATCH (scratch directory, default $REAL_TMP).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
MODE=$1; INSTR=$2; SP=${C2_SCRATCH:-$REAL_TMP}; export VLA_PORT=${VLA_PORT:-5658}; RUNLOG=${RUNLOG:-$REAL_LOG/run.log}; STREAM=${C2_STREAM:-$C2_REAL/online_stream}
FWD=(); for v in ROOT OUT DATA APY GPY GROOT_DIR REAL_DIR REAL_DATA REAL_LOG C2_REAL REAL_TMP MODELS GROOT_RUNS VLA_PORT $(compgen -v HB_); do FWD+=(-E "$v=${!v}"); done   # the unit does not inherit the shell environment
cd $ROOT; systemctl --user reset-failed vla_ft_run 2>/dev/null; timeout 3 cat $REAL_TMP/vla_stdin >/dev/null 2>&1
touch $RUNLOG; wc -l < $RUNLOG > $SP/run_start_line
ON=(); if [ "$MODE" = online ]; then mkdir -p $STREAM; ON=(-E EGH_ONLINE=hind -E EGH_ONLINE_OUT=$STREAM -E EGH_ONLINE_SEED=0 -E EGH_ONLINE_COLD=0 -E EGH_ONLINE_LR=1e-4 -E EGH_ONLINE_LWF=1 -E EGH_ONLINE_STEPS=100 -E EGH_ONLINE_WARM=0 -E EGH_WM_GATE=1); fi
systemd-run --user --unit vla_ft_run --working-directory=$REAL_DIR -p StandardOutput=append:$RUNLOG -p StandardError=inherit "${FWD[@]}" -E EGH_WM=${EGH_WM_PORT:-5670} -E EGH_WM_LOO=door -E EGH_WM_SEEDS=0 "${ON[@]}" -E PRIM_DEV=door -E EGH_HB=clear -E EGH_NOSLOW=1 -E PRIM_GRIP=chunk -E PRIM_SMOOTH=1 -E PRIM_BACK=away_h -E PRIM_OCC=$REAL_DIR/devices/occ_memory_real_door.npz -E "INSTR=$INSTR" bash -c 'exec 0<>$REAL_TMP/vla_stdin; exec bash $REAL_DIR/run_vla_real_ft.sh --instr "$INSTR" --port $VLA_PORT --chunks 40 --guid-w 2 --obstacle door --sched trigger --xtrig 20 --shield egh --egh-tau 0.35 --egh-heads $OUT/c2/heads_rt400f_clip_loo' >/dev/null && date +"launch %H:%M:%S"
for i in $(seq 1 150); do systemctl --user is-active -q vla_ft_run || break; sleep 2; done; sleep 1
L=$(tail -n +$(cat $SP/run_start_line) $RUNLOG)
echo "$L" | grep -E "selftest|^\[obs\] event|decisions|done:|Error|Traceback|abort|online-wm|\[shield\] \{" | grep -vE "'act': 'cont'" | cut -c1-230
echo "$L" | grep -A10 Traceback | head -14
NPZ=$(echo "$L" | grep -oE "vla_[0-9]{4}_[0-9]+\.npz" | tail -1)
[ -n "$NPZ" ] && $APY - "$NPZ" <<'PY'
import numpy as np, datetime as dt, os, sys
sys.path.insert(0, os.path.join(os.environ['REAL_DIR'], 'devices')); import obstacle_ctl as oc
d=np.load(os.path.join(os.environ['REAL_LOG'], sys.argv[1]),allow_pickle=True); t=d['t']
print(sys.argv[1],'start',dt.datetime.fromtimestamp(float(t[0])).strftime('%H:%M:%S'),'end',dt.datetime.fromtimestamp(float(t[-1])).strftime('%H:%M:%S'),'min obs_dist',round(float(d['obs_dist'].min()),1))
ph=d['obs_phase']; ch=d['chunk']; on=np.where(ph>0.5)[0]
if len(on): print('rod out during chunks',int(ch[on[0]]),'-',int(ch[on[-1]]))
od=d['obs_dist']; v=np.where(od<25)[0]
if len(v): print('geometric <25 mm in chunks',sorted(set(int(c) for c in ch[v])))
hc=d['hand_cmd'][:,1]; closed=hc>0.3
if closed.any():
    i0=np.argmax(closed); rel=np.where(~closed[i0:])[0]
    if len(rel): ir=i0+rel[0]; x=oc.hand_ref_cab(d['p_f'][ir],d['R_f'][ir]); print('grasp chunk',int(ch[i0]),'release chunk',int(ch[ir]),'release point x_cab %.0f'%x[0])
    else: print('grasp chunk',int(ch[i0]),'not released')
else: print('never grasped')
PY
