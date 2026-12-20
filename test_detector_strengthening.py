import unittest

from detector_strengthening import Detector, add_boxes, merge, np


class DetectorStrengtheningTests(unittest.TestCase):
    def test_fusion_retains_stronger_box_and_cap(self):
        base = np.array([[1,1,21,21,.55,0],[50,50,70,70,.65,0]],dtype=np.float32)
        other = np.array([[2,1,22,21,.80,0]],dtype=np.float32)
        np.testing.assert_array_equal(merge([base,other],2),np.vstack([other,base[1:]]))
        np.testing.assert_array_equal(merge([base,other],1),other)

    def test_tile_border_and_coordinates(self):
        image = np.zeros((100,100,3),dtype=np.uint8)
        detector = Detector.__new__(Detector)
        detector.options = {"max_det":300}
        truncated = np.array([[0,10,15,30,.8,0]],dtype=np.float32)
        whole = np.array([[10,10,25,30,.7,0]],dtype=np.float32)
        empty = np.empty((0,6),dtype=np.float32)
        detector.predict = lambda images,size:[empty,np.vstack([truncated,whole]),empty,empty]
        result = detector.by_tiles(image,empty)
        np.testing.assert_allclose(result,[[50,10,65,30,.7,0]])

    def test_candidate_cutoff_preserves_boxes(self):
        boxes = np.array([[1,2,11,22,.25,0],[4,8,11,22,.24,0]],dtype=np.float32)
        output = []
        add_boxes(output,boxes,7,.25)
        self.assertEqual(output,[[7,0,1,2,10,20,.25]])
