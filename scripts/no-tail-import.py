import sys, collections
b=open(sys.argv[1],'rb').read()
def leb(p):
    r=s=0
    while True:
        x=b[p];p+=1;r|=(x&0x7f)<<s;s+=7
        if x<0x80:return r,p
def sleb(p):
    r=s=0
    while True:
        x=b[p];p+=1;r|=(x&0x7f)<<s;s+=7
        if x<0x80:
            if x&0x40: r-=1<<s
            return r,p
p=8; code=None; nimports=0
while p<len(b):
    i=b[p];p+=1;n,q=leb(p)
    if i==2:
        c,r=leb(q)
        for _ in range(c):
            l,r=leb(r); r+=l; l,r=leb(r); r+=l; k=b[r]; r+=1
            if k==0: _,r=leb(r); nimports+=1
            elif k==1: r+=1; f=b[r]; r+=1; _,r=leb(r); r = leb(r)[1] if f&1 else r
            elif k==2: f=b[r]; r+=1; _,r=leb(r); r = leb(r)[1] if f&1 else r
            elif k==3: r+=2
    if i==10: code=(q,q+n)
    p=q+n
pairs=[]; hist=collections.Counter(); where=collections.defaultdict(list)
p,end=code; cnt,p=leb(p)
mem={0x28,0x29,0x2a,0x2b,0x2c,0x2d,0x2e,0x2f,0x30,0x31,0x32,0x33,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x3b,0x3c,0x3d,0x3e}
for f in range(cnt):
    size,p=leb(p); body_end=p+size
    nl,p=leb(p)
    for _ in range(nl): _,p=leb(p); p+=1
    while p<body_end:
        op=b[p]; p+=1
        if op in (0x02,0x03,0x04):
            bt=b[p]
            if bt in (0x40,0x7f,0x7e,0x7d,0x7c,0x7b,0x70,0x6f): p+=1
            else: _,p=sleb(p)
        elif op==0x12:
            t,p=leb(p); pairs.append((f+nimports,t))
        elif op in (0x0c,0x0d,0x10,0x14,0x15,0x20,0x21,0x22,0x23,0x24,0x25,0x26,0xd0,0xd2): _,p=leb(p)
        elif op in (0x11,0x13): _,p=leb(p); _,p=leb(p)
        elif op==0x0e:
            c,p=leb(p)
            for _ in range(c+1): _,p=leb(p)
        elif op==0x1c:
            c,p=leb(p); p+=c
        elif op in mem: _,p=leb(p); _,p=leb(p)
        elif op in (0x3f,0x40): p+=1
        elif op==0x41: _,p=sleb(p)
        elif op==0x42: _,p=sleb(p)
        elif op==0x43: p+=4
        elif op==0x44: p+=8
        elif op==0xfc:
            sub,p=leb(p); op=(0xfc<<8)|sub
            if sub in (8,):_,p=leb(p); p+=1
            elif sub==9: _,p=leb(p)
            elif sub==10: p+=2
            elif sub==11: p+=1
            elif sub in (12,14): _,p=leb(p); _,p=leb(p)
            elif sub in (13,15,16,17): _,p=leb(p)
        elif op in (0xfb,0xfd,0xfe,0x06,0x07,0x08,0x09,0x0a,0x18,0x19,0x1f):
            print('UNHANDLED prefix/op',hex(op),'in function',f+nimports); sys.exit()
        hist[op]+=1
        if op in (0x12,0x13,0x14,0x15,0x1c,0xd0,0xd1,0xd2) or op>0xff: where[hex(op)].append(f+nimports)
    p=body_end
bad=sorted({f for f, t in pairs if t < nimports})
if bad:
    sys.exit(f'{sys.argv[1]}: functions {bad} end with a tail call into a host import, which stops the page on iOS 27 Safari')
print(f'{sys.argv[1]}: {len(pairs)} tail calls, none into a host import')
