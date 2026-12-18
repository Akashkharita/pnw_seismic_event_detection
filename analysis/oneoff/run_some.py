import sys, importlib.util
spec = importlib.util.spec_from_file_location("ms", "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/wes_feedback/make_slides.py")
ms = importlib.util.module_from_spec(spec); spec.loader.exec_module(ms)
for n in sys.argv[1:]: getattr(ms, n)()
