#pragma once

#include "editor/import/3d/resource_importer_scene.h"

// Bakes Track B meshlets into the meshes of every imported scene (engine patch 0009 carries them in the surface data),
// so games load them with the mesh instead of building them at run time. The "track_b/meshlets" import option turns it
// off for a file.
class PrismMeshletImportPlugin : public EditorScenePostImportPlugin {
	GDCLASS(PrismMeshletImportPlugin, EditorScenePostImportPlugin);

public:
	virtual void get_import_options(const String &p_path, List<ResourceImporter::ImportOption> *r_options) override;
	virtual void post_process(Node *p_scene, const HashMap<StringName, Variant> &p_options) override;
};
