#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=../../..
pool_crd="$root/gateway-api-inference-extension/config/crd/bases/inference.networking.k8s.io_inferencepools.yaml"
objective_crd="$root/llm-d-router/config/crd/bases/llm-d.ai_inferenceobjectives.yaml"
keep=false
case "${1:-}" in
  --keep) keep=true ;;
  "") ;;
  *) echo "Usage: $0 [--keep]" >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then exit 2; fi

if ! command -v docker >/dev/null || ! docker info --format '{{.ServerVersion}}'; then
  echo 'SKIP live kind: Docker daemon unavailable. Validating local CRD schemas.'
  cd ../../epp_plugins
  exec go test -count=1 -v ./test/kind
fi

for tool in kind kubectl; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }; done
work=$(mktemp -d)
cluster="llm-d-smoke-$(basename "$work" | tr '[:upper:]' '[:lower:]' | tr -cd '[:alnum:]')"
export KUBECONFIG="$work/kubeconfig"
cleanup() {
  if "$keep" && [[ -s "$KUBECONFIG" ]]; then
    echo "Retained cluster $cluster, KUBECONFIG=$KUBECONFIG"
  else
    kind delete cluster --name "$cluster"
    if [[ -f "$KUBECONFIG" ]]; then rm "$KUBECONFIG"; fi
    rmdir "$work"
  fi
}
trap cleanup EXIT
kind create cluster --name "$cluster" --kubeconfig "$KUBECONFIG" --wait 120s
kubectl apply -f "$pool_crd" -f "$objective_crd"
kubectl wait --for=condition=Established --timeout=90s \
  crd/inferencepools.inference.networking.k8s.io crd/inferenceobjectives.llm-d.ai
kubectl apply -f inferencepool.yaml -f inferenceobjectives.yaml
kubectl get inferencepool,inferenceobjective
pool=qwen3-32b-pool
kubectl get inferencepool "$pool" -o name
expected=$(printf '%s\n' "agent 0 $pool" "batch -10 $pool" "chat 10 $pool")
actual=$(kubectl get inferenceobjectives -o go-template='{{range .items}}{{.metadata.name}} {{.spec.priority}} {{range .spec.poolRefs}}{{.name}}{{end}}{{"\n"}}{{end}}' | LC_ALL=C sort)
printf '%s\n' "$actual"
[[ "$actual" == "$expected" ]]
