import os
import sys
import logging
import pydicom

OUT_DIR = "./data/"
dcm_path = "/optima/data/OPTDATAMELBOURNE/52172932-25-ATDDYDAAVAAQAGAMAECAEJASE+BILAUVFJXNBKNTWXNCNJMFFFTZNRHMRVLUJND+NWMCMT/bscan.dcm"
ds = pydicom.dcmread(dcm_path)

LOG_PATH = os.path.join(OUT_DIR, "read_bscans.log")


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout)  # remove if you want file-only
    ],
)

# List all tags and values
for elem in ds:
    logging.info(elem)