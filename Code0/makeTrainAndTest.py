import pandas as pd

chunksize = 1e2
input_csv = "Dataset/sudoku.csv"
row_size = 1e5
cnt_limit = row_size / chunksize


cnt = 0
for i, chunk in enumerate(pd.read_csv(input_csv, chunksize=chunksize, dtype=str)):
    if i % 5 == 0:
        chunk.to_csv("test3.csv", mode="a", header=(i==0), index=False)
    else:
        chunk.to_csv("train3.csv", mode="a", header=(i==0), index=False)
    cnt += 1
    if(cnt > cnt_limit):
        break
    


