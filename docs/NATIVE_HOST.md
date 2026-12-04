# Native Host

Build from your own Slay the Spire 2 v0.111.0 installation and AlphaDefect commit 800db3039162647bf0ad13ed379f155cc5806f5f. Run release_tools.content_db, native_prepare and native_build as shown in the README. Set STS2_NATIVE_ROOT to your local runtime directory. Tool-based play additionally requires native_python, CPU PyTorch and the corresponding published AlphaDefect network weights. Ironclad and Necrobinder use compatible observation format 22; Defect 19, Regent 20 and Silent 23. No game assembly or network weight is bundled.
