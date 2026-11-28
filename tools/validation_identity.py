#!/usr/bin/env python3
"""Local deployment provenance for validation reports. Never print Docker environment or credentials."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
UNKNOWN = "unverified-local"


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def tool_hash():
    # Match start.sh's sorted sha256sum of tools/*.py, with stable relative paths.
    listing = "".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  tools/"+p.name+"\n"
                      for p in sorted(HERE.glob("*.py"),key=lambda p:p.name))
    return hashlib.sha256(listing.encode()).hexdigest()[:16]


def docker(*args):
    try:
        result = subprocess.run(["docker",*args],capture_output=True,text=True,timeout=15,check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError,subprocess.TimeoutExpired):
        return None


def local_docker():
    # Do not certify a remote Docker context as the local inference endpoint.
    host = os.getenv("DOCKER_HOST")
    if host and not os.getenv("DOCKER_CONTEXT"):
        return host.startswith("unix://")
    context = docker("context","show")
    return bool(context and (docker("context","inspect",context,"--format",
                                    "{{.Endpoints.docker.Host}}") or "").startswith("unix://"))


def local_image_id(image):
    if not image or image.startswith("-"):
        return None
    result = docker("image","inspect","--format","{{.Id}}",image)
    return result if result and re.fullmatch(r"sha256:[0-9a-f]{64}",result) else None


def flag(args,name,default=None):
    found = default
    for i,arg in enumerate(args):
        if arg == name and i+1 < len(args):
            found = args[i+1]
        elif arg.startswith(name+"="):
            found = arg.split("=",1)[1]
    return found


def local_instance(endpoint,model,container_name):
    url = urlsplit(endpoint)
    if url.scheme != "http" or url.hostname not in ("localhost","127.0.0.1","::1") or url.path not in ("","/"):
        return None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",container_name) or not local_docker():
        return None
    # Inspect only explicitly needed fields, not .Config.Env or credentials.
    template = "\n".join("{{json "+key+"}}" for key in (
        ".Id",".State.StartedAt",".State.Running",".Image",".Path",".Args",".HostConfig.NetworkMode",".Mounts"))
    out = docker("inspect","--type","container","--format",template,container_name)
    if not out:
        return None
    try:
        cid,started,running,image,path,args,network,mounts = map(json.loads,out.splitlines())
        port = url.port or 80
        if (not running or network!="host" or "serve" not in args or
                not any(str(x).endswith("tensorfold-native") for x in [path,*args]) or
                str(flag(args,"--port","8888"))!=str(port) or flag(args,"--name")!=model):
            return None
        patch = docker("image","inspect","--format",'{{index .Config.Labels "tf.patches"}}',image)
        if not patch or not re.fullmatch(r"[0-9a-f]{12,64}",patch):
            patch = UNKNOWN
        revision = UNKNOWN
        for m in mounts:
            if m.get("Destination")=="/models/ink":
                folder=Path(m["Source"])
                if re.fullmatch(r"[0-9a-f]{40}",folder.name):
                    try:
                        manifest=json.loads((folder/".unbound-manifest.json").read_text())
                        if manifest.get("revision")==folder.name:
                            revision=folder.name
                    except (OSError,ValueError,TypeError):
                        pass
                break
        return {"source":"local-container","container_id":cid,"started_at":started,
                "instance_id":digest([cid,started,image]),"revision":revision,
                "patch_hash":patch,"image_id":image}
    except (ValueError,TypeError,KeyError,AttributeError):
        return None


def identity(endpoint,model,container_name="inkling2-mini-tf",revision=None,
             patch_hash=None,image_id=None,expected_tool_hash=None,deployment_id=None):
    url=urlsplit(endpoint)
    if url.username is not None or url.password is not None or url.query or url.fragment:
        raise ValueError("Use API_KEY instead of credentials in API_URL.")
    actual_tool_hash=tool_hash()
    if expected_tool_hash and expected_tool_hash not in (UNKNOWN,actual_tool_hash):
        raise ValueError("supplied tool hash differs from actual validation source")
    local=local_instance(endpoint,model,container_name)
    supplied={"revision":revision,"patch_hash":patch_hash,"image_id":image_id}
    if local:
        info=dict(local)
        for key,value in supplied.items():
            if value and value!=UNKNOWN:
                if info[key]!=UNKNOWN and info[key]!=value:
                    raise ValueError(f"supplied {key} differs from the running local container")
                if info[key]==UNKNOWN:
                    info[key]=value
        if deployment_id:
            raise ValueError("--deployment-id is for a non-local deployment; local identity is discovered")
    else:
        info={k:v or UNKNOWN for k,v in supplied.items()}
        info["source"]="unverified"
        if deployment_id:
            if any(info[k]==UNKNOWN for k in supplied):
                raise ValueError("remote --deployment-id requires explicit revision, patch hash and image ID")
            info.update(source="operator-attested",instance_id=deployment_id)
    return dict(info,api_url=endpoint,model=model,tool_hash=actual_tool_hash)


def assert_resume(previous,current):
    if current.get("source") not in ("local-container","operator-attested"):
        raise ValueError("resume requires the same identifiable local container or explicit remote deployment identity")
    if previous!=current:
        raise ValueError("deployment identity changed; start a new report (old results cannot certify this deployment)")
