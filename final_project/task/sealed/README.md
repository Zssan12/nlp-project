The files in this directory are the sealed verifier inputs.

`heldout.csv` draws the channel tag independently of the intent. `shift.csv` pairs the tag with a different intent from the visible split. Search decisions in `a5/protocols.py` do not read these files. `a5/run.py` opens them after every seed has frozen its artifact.
