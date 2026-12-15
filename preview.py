"""Generate a small lossless PNG using only the Python standard library."""
import csv, struct, zlib, math
from pathlib import Path
w,h=96,64
with open('columns.csv') as f:
    rows=list(csv.DictReader(f))
raw=Path('materials.raw').read_bytes()
assert len(rows)==w*h and len(raw)==w*h*24
pixels=bytearray()
for y in range(h):
    line=[bytearray() for _ in range(3)]
    for x in range(w):
        i=y*w+x
        row=rows[i]
        a,d=int(row['count_A']),int(row['depth'])
        assert raw[i::w*h]==bytes([1]*a+[2]*(d-a)+[0]*(24-d))
        target=[float(row['target_'+k]) for k in 'rgb']
        fit=[float(row['fit_'+k]) for k in 'rgb']
        def loss(n):
            return sum((math.exp(-.1*(n*c+(d-n)*b))-t)**2
                       for (c,b),t in zip([(.15,1.1),(.64,.42),(1.25,.12)],target))
        assert loss(a)<=min(loss(n) for n in range(d+1))+1e-6
        for dest,color in zip(line,[target,fit,[a/d,.24,1-a/d]]):
            dest.extend(bytes(round(255*c**(1/2.2)) for c in color)*3)
    pixels.extend((b'\0'+(b'\xff'*24).join(line))*3)
def pack(i):
    return struct.pack('>I',i)
def chunk(tag,data):
    return pack(len(data))+tag+data+pack(zlib.crc32(tag+data))
Path('preview.png').write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',pack(w*9+16)+pack(h*3)
    +bytes([8,2,0,0,0]))+chunk(b'IDAT',zlib.compress(pixels,9))+chunk(b'IEND',b''))
