from playwright.sync_api import sync_playwright
from pathlib import Path
import sys,subprocess,json,os
def launch():
 p=subprocess.Popen([sys.argv[1],'-B','-m','qarc_core.ui','--no-browser','--port','0'],stdout=subprocess.PIPE,text=True)
 return p,p.stdout.readline().strip()
with sync_playwright() as driver:
 browser=driver.chromium.launch(headless=True);page=browser.new_page()
 for i in range(2):
  p,url=launch()
  try:
   page.goto(url);page.set_default_timeout(120000)
   page.locator('#file').set_input_files(sys.argv[2])
   for mode,b in ([('up',8),('selective',0),('selective',8)] if not i else [('up',8)]):
    page.select_option('#mode',mode);page.fill('#budget',str(b));page.click('#run')
    with page.expect_download() as evt:page.click('#save')
    r=json.loads(evt.value.path().read_bytes());assert r['mode']==mode and len(r['changed'])<=b
    print('PASS',i,mode,b,r['status'],r['timing_ms'],flush=True)
   page.locator('#file').set_input_files(dict(name='bad.jpg',mimeType='image/jpeg',buffer=b'bad'))
   page.click('#run');page.wait_for_function("document.querySelector('#msg').textContent.includes('失败')")
   print('PASS invalid image')
  finally:p.terminate();p.wait()
 browser.close()
