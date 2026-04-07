## Download ISRUC-S3 dataset
#  URL: https://sleeptight.isr.uc.pt/

mkdir -p ./data/ISRUC_S1/RawData
echo 'Make data dir: ./data/ISRUC_S1'

# cd ./data/ISRUC_S1/RawData
for s in {8..100}
do
    #wget http://dataset.isr.uc.pt/ISRUC_Sleep/subgroupI/$s.rar
    # unrar x $s.rar
    mv $s/$s ../new/
done
echo 'Download Data to "./data/ISRUC_S1/RawData" complete.'
