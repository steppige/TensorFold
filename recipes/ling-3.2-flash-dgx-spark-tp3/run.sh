#!/usr/bin/env bash
# Ling-3.2-flash EXL3 3.4 bpw on TensorFold, tensor parallel 3 over three NVIDIA DGX Spark (GB10) linked by ConnectX-7.
# Licensed under the Apache License, Version 2.0 (see LICENSE at the repository root).
#
# Engine: this checkout (ajensenwaud/TensorFold ling-850-f @536eb68b + the Ling TP3/MTP changes),
# built by build.sh into out/. Runtime: the stock NGC image nvcr.io/nvidia/pytorch:26.07-py3 with out/ mounted read-only
# at /opt/tensorfold (no image of its own). Run this script on node 0 (the one that serves HTTP); it reaches nodes 1 and 2
# over passwordless ssh and starts one container per node.
#
#   ./run.sh secret            create the shared rank key and copy it to nodes 1 and 2 (once)
#   ./run.sh sync              copy out/ (engine binary + kernels) to nodes 1 and 2
#   ./run.sh start | stop | status | logs [rank] | print
#
# Settings come from settings.env (copy settings.env.example) or from the environment; see README.md.
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
SETTINGS=${SETTINGS:-$KIT/settings.env}
[[ -f $SETTINGS ]] && { set -a; . "$SETTINGS"; set +a; }

need() { [[ -n ${!1:-} ]] || { echo "set $1 (see settings.env.example)" >&2; exit 2; }; }

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}
NAME=${CONTAINER_NAME:-ling-tf-tp3}
PACK_DIR=${PACK_DIR:-}                       # the model folder; the same path on every node unless PACK_DIR_1/2 are set
PACK_DIR_1=${PACK_DIR_1:-$PACK_DIR}
PACK_DIR_2=${PACK_DIR_2:-$PACK_DIR}
REMOTE_KIT=${REMOTE_KIT:-$KIT}              # where out/ lives on nodes 1 and 2 (./run.sh sync copies it there)
SSH_USER=${SSH_USER:-$(id -un)}
NODE0_IP=${NODE0_IP:-}                       # node 0 as nodes 1/2 see it on the bootstrap network (NCCL_COMM_ID)
NODE1_IP=${NODE1_IP:-}                       # ssh/rsync addresses of nodes 1 and 2 (a CX7 address makes sync fast)
NODE2_IP=${NODE2_IP:-}
BOOT_IFNAME=${BOOT_IFNAME:-enP7s7}           # netdev carrying NODE0_IP's subnet (NCCL bootstrap only; data rides RoCE)
BOOT_IFNAME_0=${BOOT_IFNAME_0:-$BOOT_IFNAME}; BOOT_IFNAME_1=${BOOT_IFNAME_1:-$BOOT_IFNAME}; BOOT_IFNAME_2=${BOOT_IFNAME_2:-$BOOT_IFNAME}
NCCL_HCAS=${NCCL_HCAS:-rocep1s0f0,roceP2p1s0f0,rocep1s0f1,roceP2p1s0f1}
ROCE_HCAS=${ROCE_HCAS:-rocep1s0f0,rocep1s0f1} # one RDMA function per CX7 port (triangle: each port reaches one peer)
NCCL_PORT=${NCCL_PORT:-29671}
PORT=${PORT:-8000}
HOST=${HOST:-0.0.0.0}
SERVED=${SERVED:-Ling-3.2-flash}
CONTEXT=${CONTEXT:-262144}
PARALLEL=${PARALLEL:-auto}
MTP=${MTP:-1}                                # 1: one MTP draft per step on rank 0 (TF_LING_MTP); 0: off
MOE_EXTRA=${MOE_EXTRA:-}                     # a,b,c: in how many MoE layers each rank keeps the 10th expert block
YARN=${YARN:-auto}                           # auto: YaRN x4 only past the trained 262144; or a factor; empty: off
RESERVE_GIB=${RESERVE_GIB:-}                 # TENSORFOLD_MEMORY_RESERVE_GIB (engine default: 1/10 of RAM)
PREFILL_SHARE=${PREFILL_SHARE:-}             # TENSORFOLD_PREFILL_SHARE (empty: engine default)
CONTEXT_CEILING=${CONTEXT_CEILING:-524288}   # TF_LING_CONTEXT_CEILING: allows --context past config.json's 262144
WAIT_TIMEOUT=${WAIT_TIMEOUT:-3600}
EXTRA_ARGS=${EXTRA_ARGS:-}
CACHE_REL=${CACHE_REL:-.cache/ling-tf-tp3}    # per-node HOME of the engine (checkpoint digest cache, rank key)

# Slots by context, measured with MTP on, MOE_EXTRA=11,25,32, RESERVE_GIB=4 (one 430080 slot = 4.37 GiB on every rank
# + 0.46 GiB on rank 0 for the MTP; the MLA latent cache is replicated on every rank). 7 slots up to 327680 is computed,
# not measured.
if [[ $YARN == auto ]]; then if (( CONTEXT > 262144 )); then YARN=4; else YARN=; fi; fi
if [[ $PARALLEL == auto ]]; then
  if (( CONTEXT <= 294912 )); then PARALLEL=8; elif (( CONTEXT <= 327680 )); then PARALLEL=7; else PARALLEL=6; fi
fi

NODES=(local "$SSH_USER@$NODE1_IP" "$SSH_USER@$NODE2_IP")
PACKS=("$PACK_DIR" "$PACK_DIR_1" "$PACK_DIR_2")
BOOTDEV=("$BOOT_IFNAME_0" "$BOOT_IFNAME_1" "$BOOT_IFNAME_2")
log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
on() { local r=$1; shift; if [[ ${NODES[r]} == local ]]; then bash -c "$*"; else ssh -o BatchMode=yes "${NODES[r]}" "$*"; fi; }
check() { need NODE0_IP; need NODE1_IP; need NODE2_IP; need PACK_DIR; }

knobs() { local k=""
  [[ -n $MOE_EXTRA ]] && k+=" -e TF_LING_MOE_EXTRA=$MOE_EXTRA"
  [[ -n $YARN ]] && k+=" -e TF_LING_YARN=$YARN"
  [[ -n $RESERVE_GIB ]] && k+=" -e TENSORFOLD_MEMORY_RESERVE_GIB=$RESERVE_GIB"
  [[ -n $PREFILL_SHARE ]] && k+=" -e TENSORFOLD_PREFILL_SHARE=$PREFILL_SHARE"
  echo "$k"; }

secret() { # one owner-only key, the same on every rank (TF_RANK_SECRET_FILE, 32-4096 bytes)
  check
  local f="\$HOME/$CACHE_REL/home/rank.secret" key
  on 0 "mkdir -p \$HOME/$CACHE_REL/home && [ -s $f ] || (umask 077; head -c 48 /dev/urandom | base64 -w0 > $f)"
  key=$(on 0 "cat $f")
  for r in 1 2; do printf '%s' "$key" | on $r "mkdir -p \$HOME/$CACHE_REL/home && umask 077 && cat > $f && chmod 600 $f"; done
  log "rank key in ~/$CACHE_REL/home/rank.secret on all three nodes"
}

sync_engine() { # out/ (engine binary + grammar library + kernels) to nodes 1 and 2
  check
  [[ -x $KIT/out/native/bin/tensorfold-native ]] || { echo "no engine in $KIT/out: run ./build.sh first" >&2; exit 1; }
  local r
  for r in 1 2; do
    on $r "mkdir -p '$REMOTE_KIT/out'"
    rsync -a --delete "$KIT/out/" "${NODES[r]}:$REMOTE_KIT/out/"
  done
}

rank_cmd() {
  local r=$1 kitdir=$KIT net=""
  (( r > 0 )) && kitdir=$REMOTE_KIT
  (( r == 0 )) && net="--host $HOST --port $PORT --name $SERVED"
  cat <<EOF
mkdir -p \$HOME/$CACHE_REL/home && docker rm -f $NAME >/dev/null 2>&1; docker run -d --name $NAME --network host --ipc host \
 --gpus all --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864 \
 --user \$(id -u):\$(id -g) -v ${PACKS[r]}:/model:ro -v $kitdir/out:/opt/tensorfold:ro -v \$HOME/$CACHE_REL/home:/cache/home \
 -e HOME=/cache/home -e TENSORFOLD_NO_UPDATE_CHECK=1 -e TENSORFOLD_NO_LIVE=1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
 -e LD_LIBRARY_PATH=/opt/tensorfold/native/lib:/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu \
 -e TF_RANK_SECRET_FILE=/cache/home/rank.secret -e TF_LING_RANK=$r -e TF_LING_WORLD=3 -e NCCL_COMM_ID=$NODE0_IP:$NCCL_PORT \
 -e NCCL_SOCKET_IFNAME=${BOOTDEV[r]} -e NCCL_IB_HCA=$NCCL_HCAS -e NCCL_CROSS_NIC=1 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 \
 -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_RUNTIME_CONNECT=1 -e NCCL_CUMEM_ENABLE=1 -e NCCL_CUMEM_HOST_ENABLE=0 \
 -e NCCL_MIN_NCHANNELS=4 -e NCCL_MAX_NCHANNELS=4 -e TF_LING_CONTEXT_CEILING=$CONTEXT_CEILING \
 -e TF_ROCE=${TF_ROCE:-1} -e TF_ROCE_HCA=$ROCE_HCAS -e TF_LING_MTP=$MTP $(knobs) \
 --entrypoint /opt/tensorfold/native/bin/tensorfold-native $IMAGE \
 serve /model --context $CONTEXT --parallel $PARALLEL --no-update-check $net $EXTRA_ARGS
EOF
}

start() {
  check
  on 0 "[ -s \$HOME/$CACHE_REL/home/rank.secret ]" || secret
  [[ ${SYNC:-1} == 1 ]] && sync_engine
  log "context $CONTEXT x $PARALLEL slots, MTP=$MTP, YaRN=${YARN:-off}, MOE_EXTRA=${MOE_EXTRA:-default}"
  local r st
  for r in 2 1 0; do log "rank $r: start"; on $r "$(rank_cmd $r)" >/dev/null; done
  log "waiting for :$PORT (timeout ${WAIT_TIMEOUT}s; loading 227 GB takes minutes)"
  local t0=$SECONDS
  until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; do
    for r in 0 1 2; do
      st=$(on $r "docker inspect -f '{{.State.Status}}' $NAME 2>/dev/null" || echo gone)
      [[ $st == running ]] || { log "rank $r is $st"; logs $r | tail -30 >&2; stop; return 1; }
    done
    (( SECONDS - t0 < WAIT_TIMEOUT )) || { log "timeout"; stop; return 1; }
    sleep 10
  done
  log "ready in $((SECONDS - t0)) s: http://$HOST:$PORT/v1"
}

stop() { local r; for r in 0 1 2; do on $r "docker rm -f $NAME >/dev/null 2>&1 || true"; done; }
status() { local r; for r in 0 1 2; do printf 'rank %d: ' $r; on $r "docker inspect -f '{{.State.Status}} {{.State.StartedAt}}' $NAME 2>/dev/null || echo absent"; done; }
logs() { on "${1:-0}" "docker logs $NAME 2>&1"; }

case "${1:-}" in
  start) start ;; stop) stop ;; status) status ;; logs) logs "${2:-0}" ;; sync) sync_engine ;; secret) secret ;;
  print) check; for r in 0 1 2; do echo "# rank $r"; rank_cmd $r; done ;;
  *) echo "usage: $0 start|stop|status|logs [rank]|sync|secret|print" >&2; exit 2 ;;
esac
