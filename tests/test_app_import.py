def test_streamlit_app_module_imports() -> None:
    import app

    assert app.PAGES == [
        "Dashboard",
        "Upload MRI",
        "Image Preprocessing",
        "Segmentation Analysis",
        "Classification",
        "Model Evaluation",
        "About & Limitations",
    ]
    assert callable(app.main)
    assert callable(app.render_dashboard)
    assert callable(app.render_segmentation)
