"""Offline publication checks. Never prints matched credential values."""
import re
from pathlib import PurePosixPath

# These signatures complement review; they do not establish absence of all secrets.
SIGNATURES = {
    'private key': rb'-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\r\n]+[A-Za-z0-9+/=]{20,}',
    'GitHub token': rb'\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})\b',
    'AWS access key': rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b',
    'Hugging Face token': rb'\bhf_[A-Za-z0-9]{30,}\b',
    'API key': rb'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{40,}\b',
}
FORBIDDEN_SUFFIXES = {'.pt', '.pth', '.safetensors', '.pkl', '.pickle', '.pem', '.key',
                      '.mp4', '.mov', '.avi', '.zip', '.tar', '.gz', '.7z', '.db', '.sqlite'}


def check_payload(relative, data):
    path = PurePosixPath(relative)
    if (path.suffix.lower() in FORBIDDEN_SUFFIXES or path.name == '.env'
            or path.name.startswith('.env.') or path.name in {'id_rsa', 'id_ed25519', 'credentials'}):
        raise ValueError(f'Non-source payload: {relative}')
    if len(data) > 5 * 1024**2:
        raise ValueError(f'Oversized source payload: {relative}')
    if path.suffix.lower() in {'.npy', '.npz'}:
        raise ValueError(f'Benchmark arrays belong in the independent dataset release: {relative}')
    if (path.parts[0]=='dataset' or relative=='configs/benchmark-inputs.json'
            or relative=='experiments/forge/roster.json'
            or relative.startswith(('experiments/idm/recipes/','experiments/forge/package/cases/','experiments/forge/package/inputs/'))):
        raise ValueError(f'Benchmark data belongs in the independent dataset release: {relative}')
    for rule, pattern in SIGNATURES.items():
        if re.search(pattern, data):
            raise ValueError(f'{rule} signature in {relative}; content suppressed')


def check_markdown_links(root, files):
    """Check relative file destinations, not external URLs or heading anchors."""
    for path in files:
        if path.suffix.lower() != '.md':
            continue
        for match in re.finditer(r'!?\[[^\]\n]*\]\(([^)\n]+)\)', path.read_text(encoding='utf-8')):
            target = match.group(1).strip().split('#', 1)[0]
            if not target or re.match(r'[A-Za-z][A-Za-z0-9+.-]*:', target):
                continue
            if not (path.parent / target).exists():
                raise ValueError(f'Broken relative link in {path.relative_to(root)}: {target}')
