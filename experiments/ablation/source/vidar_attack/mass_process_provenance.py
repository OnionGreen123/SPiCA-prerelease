"""Linux boot/start/UID/ancestry receipts for this sample's own launched workers."""
import datetime,json,os
from pathlib import Path

def own_process():
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();rows=[];pid=os.getpid()
    for _ in range(8):
        root=Path('/proc')/str(pid)
        text=(root/'stat').read_text();fields=text[text.rfind(')')+2:].split()
        parent=int(fields[1]);uid=(root/'status').read_text().split('Uid:')[1].splitlines()[0].split()[0]
        rows.append(dict(pid=pid,parent_pid=parent,start_ticks=int(fields[19]),uid=int(uid)))
        if parent<=1:break
        pid=parent
    return dict(observed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),boot_id=boot,ancestry=rows,
        CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),actual_GPU_worker_inventory_not_inferred=True)

def save_identity(path, **context):
    Path(path).write_text(json.dumps({**context,**own_process()},indent=2)+'\n')
