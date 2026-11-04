from cloudrec.labels import CLOUD_LABELS
from cloudrec.sources import CCSN_CODE_TO_LABEL, IMGW_FOLDER_TO_LABEL


def test_ccsn_codes_cover_all_cloud_labels():
    assert set(CCSN_CODE_TO_LABEL.values()) == set(CLOUD_LABELS)


def test_imgw_folders():
    assert set(IMGW_FOLDER_TO_LABEL.values()) == (set(CLOUD_LABELS) - {"contrail"}) | {"clear_sky"}
