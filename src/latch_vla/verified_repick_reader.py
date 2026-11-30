"""Contact-verified VideoRepick reader: frozen JEV answers plus RGB contact evidence."""

import json
from pathlib import Path
from contact_reader_v3 import ContactReaderV3
from landing_features import prepare_features


class VerifiedRepickReader:
    def __init__(self,folder):
        self.root=Path(folder)
        self.selection=json.loads((self.root/'selection.json').read_text())
        self.reader=ContactReaderV3(self.selection)

    def requests(self,task,inputs):
        if task!='VideoRepick':return []
        requests=[]
        for v in inputs['views']:
            if v.get('arm')!='baseline' and not ('arm' not in v and v.get('pipeline')=='joint'):continue
            requests.append(dict(videos={v['view']:inputs['videos'][v['view']]},
                questions=[q for q in inputs['questions'] if q['view']==v['view']],
                packed=True,baseline=True,fps=4.0,context=2048))
        return requests

    def prepare_evidence(self,frames):
        return prepare_features(frames)

    def __call__(self,task,inputs=None,records=None,previous_output=None,*,frames=None,features=None):
        if task!='VideoRepick':return previous_output
        if features is None:
            if frames is None:raise ValueError('VideoRepick evidence verification requires full RGB history or its RGB-derived features.')
            features=self.prepare_evidence(frames)
        return self.reader(task,inputs,records,features,previous_output)

