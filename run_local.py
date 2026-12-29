"""Run the unchanged frozen candidate on loopback. No external sharing."""
from pathlib import Path
import sys,os,tempfile
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent/'backend'))
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','OPENCV_FFMPEG_THREADS']:
 os.environ[k]='1'
if __name__=='__main__':
 with tempfile.TemporaryDirectory(prefix='smarttennis13-') as tmp:
  os.environ['COACH_DATA_DIR']=str(Path(tmp)/'coach')
  os.environ['MPLCONFIGDIR']=str(Path(tmp)/'mpl')
  tempfile.tempdir=tmp
  import cv2,uvicorn
  cv2.setNumThreads(1)
  print('SmartTennis R13   http://127.0.0.1:8313/   Ctrl+C to stop',flush=True)
  uvicorn.run('app:app',host='127.0.0.1',port=8313,access_log=False,loop='asyncio',ws='none')

