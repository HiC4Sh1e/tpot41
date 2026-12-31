import subprocess,re,sys
def smi(*args):
    return subprocess.check_output(['npu-smi','info',*map(str,args)],text=True,timeout=15)
mapping=[s.split() for s in smi('-m').splitlines()]
busy=[]
for device in range(8,16):
    card,chip=divmod(device,2)
    if [str(card),str(chip),str(device),str(device),'Ascend910'] not in mapping:
        sys.exit('unknown mapping '+str(device))
    def query(t): return smi('-t',t,'-i',card,'-c',chip)
    proc=query('proc-mem').strip()
    usage=query('usages')
    rates=[int(re.search(name+r' Usage Rate\(%\)\s*:\s*(\d+)',usage).group(1)) for name in ('HBM','Aicore','Aivector')]
    print(device,proc,rates,flush=True)
    if proc!='No process in device.' or rates[0]>5 or any(rates[1:]):busy.append(device)
if busy:sys.exit('busy '+str(busy))
print('Process checks clear. Container availability still required.')
