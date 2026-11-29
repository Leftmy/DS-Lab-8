from src.tasks import CNN


def test_cnn_has_required_architecture():
    model = CNN()

    conv_layers = [layer for layer in model.layers if layer.__class__.__name__ == "Conv2D"]
    pooling_layers = [
        layer for layer in model.layers if layer.__class__.__name__ == "MaxPooling2D"
    ]
    batch_norm_layers = [
        layer for layer in model.layers if layer.__class__.__name__ == "BatchNormalization"
    ]

    assert [layer.filters for layer in conv_layers] == [128, 256, 512]
    assert all(layer.kernel_size == (3, 3) for layer in conv_layers)
    assert all(layer.strides == (2, 2) for layer in conv_layers)
    assert all(layer.padding == "same" for layer in conv_layers)
    assert len(pooling_layers) == 3
    assert len(batch_norm_layers) == 3
    assert model.input_shape == (None, 180, 180, 3)
    assert model.output_shape == (None, 2)
