
train  = "a"
test   = "b"
val    = "c"


for i in train, test , val:
    print(i + ".csv")


# for split in val train test; do
#     echo "Processing $split..."
#     python main.py run bg_prompt ${split}.csv
# done