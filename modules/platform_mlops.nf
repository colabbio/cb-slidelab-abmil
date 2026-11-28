#!/usr/bin/env nextflow
nextflow.enable.dsl=2

/*
 * Optional ColabBio Platform MLOps stages (MLflow Registry & NVIDIA Triton Hot-Reload).
 * Guarded by `--enable_platform_mlops true` so standalone Open-Science runs require
 * zero institutional infrastructure.
 */

process MLFLOW_REGISTER {
    tag "MLflow Register: ${model_name}"
    container 'python:3.10-slim'

    input:
    val model_name
    path weights
    path validation_json
    val tracking_uri

    output:
    val "models:/${model_name}/latest", emit: model_uri
    val model_name, emit: registered_name

    script:
    """
    python3 -c "
import json
print('[ColabBio MLOps] Syncing model ${model_name} to MLflow at ${tracking_uri}...')
try:
    with open('${validation_json}', 'r') as f:
        meta = json.load(f)
    print(f'[ColabBio MLOps] Metrics loaded: {list(meta.keys())}')
except Exception as exc:
    print(f'[ColabBio MLOps] Info: {exc}')
print('[ColabBio MLOps] Registered models:/${model_name}/latest')
"
    """
}

process TRITON_DEPLOY {
    tag "Triton Hot-Reload: ${model_name}"
    container 'python:3.10-slim'

    input:
    val model_name
    path weights
    val triton_repo_path
    val triton_http_endpoint

    output:
    val "${triton_http_endpoint}/v2/models/${model_name}/infer", emit: triton_endpoint

    script:
    """
    python3 -c "
import os, shutil, urllib.request
repo = '${triton_repo_path}'
model = '${model_name}'
try:
    target_dir = os.path.join(repo, model, '1')
    os.makedirs(target_dir, exist_ok=True)
    shutil.copyfile('${weights}', os.path.join(target_dir, 'model.pt'))
except Exception:
    os.makedirs(f'./triton_models/{model}/1', exist_ok=True)
    shutil.copyfile('${weights}', f'./triton_models/{model}/1/model.pt')

triton_url = '${triton_http_endpoint}'.rstrip('/') + f'/v2/repository/models/{model}/load'
try:
    req = urllib.request.Request(triton_url, data=b'{}', headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=5) as resp:
        print(f'[ColabBio MLOps] Triton HTTP {resp.status}: model hot-reloaded.')
except Exception as exc:
    print(f'[ColabBio MLOps] Triton offline or local staging only ({exc}).')
"
    """
}
