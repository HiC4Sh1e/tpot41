import torch,torch_npu,itertools
torch.npu.set_device(0)
torch.manual_seed(99)
torch.set_num_threads(1)
for dim in (-1,-2):
    samples=[]
    for _ in range(100):
        x=(torch.randn(1,1,4,4).npu().softmax(-1)+1e-6)
        s=x.sum(dim,keepdim=True)
        y=x/(s+1e-6)
        samples.append([x.cpu(),s.cpu(),y.cpu()])
    x,s,y=[torch.cat(v) for v in zip(*samples)]
    print('div',dim,int((x/(s+1e-6)!=y).sum()),int((x*(1/(s+1e-6))!=y).sum()))
    errors=[]
    for perm in itertools.permutations(range(4)):
        a,b,c,d=[x.select(dim,i).unsqueeze(dim) for i in perm]
        errors.extend([(int((z!=s).sum()),perm,j) for j,z in enumerate([a+b+c+d,(a+b)+(c+d)])])
    print(sorted(errors)[:6])
