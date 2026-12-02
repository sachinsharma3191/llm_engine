# Kubernetes (staged)

`backend.yaml` carries the probe and resource settings that the Compose smoke run
depends on:

- Readiness is `/health/ready`, which is false until the model loads, the queue has
  room, and the service is not draining.
- Liveness is `/health/live`, which fails if the engine thread dies or startup fails.
- A `startupProbe` allows up to 10 minutes for the first model download.
- `terminationGracePeriodSeconds: 40` exceeds the server's 30-second graceful shutdown.

Create the secret out of band, never in Git:

```bash
kubectl create secret generic engine-secrets --from-literal=ENGINE_ADMIN_TOKEN="$(python -c 'import secrets;print(secrets.token_urlsafe(32))')"
kubectl apply -f deployment/kubernetes/backend.yaml
```

Status: staged. Not applied to a cluster in this repository yet. The distributed
cache and multi-replica routing are not part of this deployment.
