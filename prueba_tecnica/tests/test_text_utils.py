from app.utils.text import clean, norm

def test_clean():
    assert clean(' Hello  World ') == 'hello world'

def test_norm():
    assert norm('canción') == 'cancion'
