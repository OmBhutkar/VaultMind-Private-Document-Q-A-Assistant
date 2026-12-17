===========================================================================
  OCR Extractor  —  how to run it on your computer
===========================================================================

WHAT THIS IS
    A small web app that reads text out of images (printed or handwritten,
    many languages). It runs entirely on your own machine.


-------------------------------------------------------------------
  WINDOWS  (this is you)
-------------------------------------------------------------------
  1. Unzip this folder somewhere, e.g. your Desktop.
  2. Double-click:   START_HERE_Windows.bat
  3. Wait. The FIRST time it will install what it needs and download
     the OCR models — this takes a few minutes and needs internet.
     Leave the black window open.
  4. Your browser opens at  http://127.0.0.1:5000  — use the app there.

  Every time after that, just double-click START_HERE_Windows.bat again;
  it starts in a couple of seconds.

  To stop the app: close the black window (or press Ctrl+C in it).


-------------------------------------------------------------------
  macOS / LINUX
-------------------------------------------------------------------
  1. Unzip the folder.
  2. Open a terminal in this folder and run:
         bash start_here_mac_linux.sh
  3. First run installs everything; then open  http://127.0.0.1:5000


-------------------------------------------------------------------
  REQUIREMENTS
-------------------------------------------------------------------
  * Python 3.9, 3.10, 3.11 or 3.12 must be installed.
      IMPORTANT: the OCR engine (PaddlePaddle) does NOT support Python
      3.13 or newer yet. If you have 3.13+, install Python 3.12 as well:
          https://www.python.org/downloads/release/python-3129/
      The launcher automatically prefers a supported version if one is
      installed. On Windows, TICK "Add Python to PATH" during install.
      (If you switch Python versions, delete the ".venv" folder first.)
  * Internet connection for the first run only (to install packages
    and download the OCR models). After that it works offline with
    the built-in PaddleOCR engine.


-------------------------------------------------------------------
  THE AI MODELS (all stored in the "models" folder)
-------------------------------------------------------------------
  Every model is downloaded into the "models" folder next to this file
  (nothing goes to your user profile). To download all of them at once
  (about 9 GB, needs internet and ~8 GB of free RAM), run once in a
  terminal in this folder:

         .venv\Scripts\python tools\download_models.py

  To see what is already there:  ... tools\download_models.py --check

  Search uses BGE-M3 (run with ONNX Runtime) once it is downloaded; until
  then it uses a smaller model (multilingual-e5-small), so the app works
  right away. See README.md, section "Models".


-------------------------------------------------------------------
  OTHER LANGUAGES (Tamil, Telugu, Arabic, Russian, Thai, ...)
-------------------------------------------------------------------
  You never choose a language: upload a document and every line of it is
  read in its own script, so one page can mix English, Tamil and Hindi.
  The first time you upload a page in one of the less common scripts the
  app downloads that language's model (a few seconds, needs internet).
  To fetch them all up front instead, run once:

         py setup_ocr_models.py

  Bengali, Gujarati, Punjabi (Gurmukhi) and Malayalam have no local OCR
  model: such pages are marked "needs review" instead of being guessed.
  See ocr/README.md for details, tests and troubleshooting.


-------------------------------------------------------------------
  GETTING THE MOST EXACT TRANSCRIPTION
-------------------------------------------------------------------
  There are two engines in the "Engine" dropdown:

  * PaddleOCR  - runs 100% locally, no key. Good for clean printed
                 text. It reads line by line and may miss unusual
                 symbols (like the Rx symbol) or faint handwriting.

  Note: the previous "column grid" output (text split with | | | )
  has been turned off, so text now comes out as plain top-to-bottom
  lines, exactly as written.


-------------------------------------------------------------------
  NOTES
-------------------------------------------------------------------
  * The default engine (PaddleOCR) runs 100% locally — no account or
    key needed.
  * Images are never sent to any online OCR service.
  * The file  .env  in this folder holds your settings and SECRET_KEY —
    do NOT share this folder/zip publicly with the .env file inside.
  * If something fails during install, delete the ".venv" folder and
    run the launcher again for a clean setup.
  * First image after starting may take ~30 seconds while models load;
    it is fast after that.
===========================================================================
