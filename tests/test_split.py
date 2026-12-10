import numpy as np
from scipy import ndimage

from worker import postprocess

GSD = (0.3, 0.3)


def pieces(mask):
    return ndimage.label(postprocess.split_touching(mask, GSD))[1]


def test_two_houses_joined_by_a_wall_are_cut_apart():
    mask = np.zeros((60, 100), bool)
    mask[10:50, 5:45] = True  # 12 x 12 m house
    mask[10:50, 55:95] = True  # its neighbour
    mask[27:33, 45:55] = True  # 1.8 m wide join
    assert ndimage.label(mask)[1] == 1
    assert pieces(mask) == 2


def test_a_row_of_three_touching_houses_gives_three():
    mask = np.zeros((40, 130), bool)
    for x in (5, 47, 89):
        mask[5:35, x:x + 36] = True
    for x in (41, 83):  # narrower strips where neighbouring roofs meet
        mask[16:24, x:x + 6] = True
    assert pieces(mask) == 3


def test_single_buildings_are_not_cut():
    rectangle = np.zeros((60, 140), bool)
    rectangle[10:40, 10:130] = True  # long 9 x 36 m building
    l_shape = np.zeros((80, 80), bool)
    l_shape[10:70, 10:30] = True
    l_shape[50:70, 10:70] = True
    for mask in (rectangle, l_shape):
        assert pieces(mask) == 1


def test_area_is_almost_unchanged_and_thin_shapes_are_kept():
    mask = np.zeros((60, 100), bool)
    mask[10:50, 5:45] = mask[10:50, 55:95] = mask[27:33, 45:55] = True
    mask[55:57, 0:100] = True  # 2-pixel strip with no clear centre
    out = postprocess.split_touching(mask, GSD)
    assert out[55:57].all()
    assert out.sum() >= 0.97 * mask.sum()


def test_clean_only_splits_when_asked():
    mask = np.zeros((60, 100), bool)
    mask[10:50, 5:45] = mask[10:50, 55:95] = mask[27:33, 45:55] = True
    assert ndimage.label(postprocess.clean("building", mask, GSD))[1] == 1
    assert ndimage.label(postprocess.clean("building", mask, GSD, split=True))[1] == 2
