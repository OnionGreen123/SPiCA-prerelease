"""Prepare temporal review panels from newly loaded CPU tensors/decoded videos."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from .mass_registration import sha

def panels(raw,native,directory, *, full_resolution):
    directory=Path(directory);directory.mkdir(exist_ok=False)
    frames=raw.detach().float().clamp(-1,1).add(1).mul(127.5).round().byte().permute(1,2,3,0).numpy()
    native=np.asarray(native)
    if frames.shape!=native.shape or not len(frames):raise ValueError('Temporal panel inputs differ')
    h,w=frames.shape[1:3];files=[]
    def sheet(array,indices,name,size,columns):
        tw,th=size;rows=(len(indices)+columns-1)//columns
        canvas=Image.new('RGB',(columns*tw,rows*(th+20)),(245,245,245));draw=ImageDraw.Draw(canvas)
        for position,index in enumerate(indices):
            x=(position%columns)*tw;y=(position//columns)*(th+20)
            frame=Image.fromarray(array[index]);frame=frame if frame.size==size else frame.resize(size)
            canvas.paste(frame,(x,y+20));draw.text((x+3,y+3),f'{name} frame {index}',fill='black')
        path=directory/(name+'.png');canvas.save(path)
        files.append(dict(path=str(path),sha256=sha(path),frame_indices=indices,frame_display_size=list(size)))
    if full_resolution:
        for kind,array in [('raw',frames),('native',native)]:
            for start in range(0,len(frames),9):sheet(array,list(range(start,min(start+9,len(frames)))),f'{kind}_{start:02d}_{start+8:02d}',(w,h),3)
        scope=f'PREPARED_FOR_REVIEW all{len(frames)} raw and native at source{w}x{h}; full composite intact'
    else:
        sheet(native,list(range(len(frames))),'native_overview',(max(1,w//4),max(1,h//4)),9)
        for kind,array in [('raw',frames),('native',native)]:sheet(array,list(range(0,len(frames),10)),kind+'_sampled',(max(1,w//2),max(1,h//2)),3)
        scope=f'PREPARED_FOR_INTERMEDIATE_REVIEW {len(frames)} native frames and sampled raw frames; composite intact'
    return dict(scope=scope,files=files,full_resolution=full_resolution,independently_reviewed=False,automatic_visual_pass_claimed=False)
