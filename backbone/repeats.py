from check import *
rows=[]
for seed in [22,23]:
    rows+=check('search',seed,['A'])
with (root/'reference.csv').open('w') as file:
    w=csv.DictWriter(file,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
