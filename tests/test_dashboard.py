from pathlib import Path
from streamlit.testing.v1 import AppTest
def test_dashboard_renders():
    at=AppTest.from_file(Path(__file__).resolve().parents[1]/"app.py",default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs)==3
    at.multiselect[0].set_value([]).run()
    assert not at.exception
    assert any(m.value=="Abstain" for m in at.metric)
