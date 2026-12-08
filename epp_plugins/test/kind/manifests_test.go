package kind

import (
	"io"
	"os"
	"path/filepath"
	"testing"

	objective "github.com/llm-d/llm-d-router/apix/v1"
	"github.com/stretchr/testify/require"
	apiext "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions"
	crdv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	"k8s.io/apiextensions-apiserver/pkg/apiserver/schema"
	"k8s.io/apiextensions-apiserver/pkg/apiserver/schema/cel"
	"k8s.io/apiextensions-apiserver/pkg/apiserver/schema/defaulting"
	"k8s.io/apiextensions-apiserver/pkg/apiserver/schema/pruning"
	"k8s.io/apiextensions-apiserver/pkg/apiserver/validation"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	kyaml "k8s.io/apimachinery/pkg/util/yaml"
	celconfig "k8s.io/apiserver/pkg/apis/cel"
	poolapi "sigs.k8s.io/gateway-api-inference-extension/api/v1"
	"sigs.k8s.io/yaml"
)

func validateManifests(t *testing.T, crdPath, manifest string) []unstructured.Unstructured {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("../../../deploy/kind/crds", filepath.Base(crdPath)))
	require.NoError(t, err)
	var crd crdv1.CustomResourceDefinition
	require.NoError(t, yaml.UnmarshalStrict(raw, &crd))
	var spec apiext.JSONSchemaProps
	for _, v := range crd.Spec.Versions {
		if v.Name == "v1" && v.Served {
			require.NoError(t, crdv1.Convert_v1_JSONSchemaProps_To_apiextensions_JSONSchemaProps(v.Schema.OpenAPIV3Schema, &spec, nil))
			break
		}
	}
	require.Equal(t, "object", spec.Type, "CRD must serve v1")
	validator, _, err := validation.NewSchemaValidator(&spec)
	require.NoError(t, err)
	structural, err := schema.NewStructural(&spec)
	require.NoError(t, err)
	rules := cel.NewValidator(structural, true, celconfig.PerCallLimit)
	f, err := os.Open(filepath.Join("../../../deploy/kind", manifest))
	require.NoError(t, err)
	defer f.Close()
	docs := kyaml.NewYAMLOrJSONDecoder(f, 4096)
	var result []unstructured.Unstructured
	for {
		var obj unstructured.Unstructured
		err := docs.Decode(&obj)
		if err == io.EOF {
			break
		}
		require.NoError(t, err)
		require.Equal(t, crd.Spec.Group+"/v1", obj.GetAPIVersion())
		require.Equal(t, crd.Spec.Names.Kind, obj.GetKind())
		unknown := pruning.PruneWithOptions(obj.Object, structural, true, schema.UnknownFieldPathOptions{TrackUnknownFieldPaths: true})
		require.Empty(t, unknown, "unknown fields would be pruned")
		defaulting.Default(obj.Object, structural)
		require.Empty(t, validation.ValidateCustomResource(nil, obj.Object, validator))
		errors, _ := rules.Validate(t.Context(), nil, structural, obj.Object, nil, celconfig.RuntimeCELCostBudget)
		require.Empty(t, errors)
		result = append(result, obj)
	}
	return result
}

func TestControlPlaneManifests(t *testing.T) {
	pools := validateManifests(t, "gateway-api-inference-extension/config/crd/bases/inference.networking.k8s.io_inferencepools.yaml", "inferencepool.yaml")
	require.Len(t, pools, 1)
	var pool poolapi.InferencePool
	require.NoError(t, runtime.DefaultUnstructuredConverter.FromUnstructured(pools[0].Object, &pool))
	require.Equal(t, "qwen3-32b-pool", pool.Name)
	require.EqualValues(t, "vllm-qwen3-32b", pool.Spec.Selector.MatchLabels["app"])
	require.Equal(t, []poolapi.Port{{Number: 8000}}, pool.Spec.TargetPorts)
	picker := pool.Spec.EndpointPickerRef
	require.NotNil(t, picker)
	require.EqualValues(t, "epp-objective", picker.Name)
	require.NotNil(t, picker.Port)
	require.EqualValues(t, 9002, picker.Port.Number)
	t.Logf("InferencePool %s: app=%s target=8000 picker=%s:9002", pool.Name, pool.Spec.Selector.MatchLabels["app"], picker.Name)
	objs := validateManifests(t, "llm-d-router/config/crd/bases/llm-d.ai_inferenceobjectives.yaml", "inferenceobjectives.yaml")
	require.Len(t, objs, 3)
	priorities := map[string]int32{}
	for _, item := range objs {
		var obj objective.InferenceObjective
		require.NoError(t, runtime.DefaultUnstructuredConverter.FromUnstructured(item.Object, &obj))
		require.Equal(t, pool.Namespace, obj.Namespace)
		require.Len(t, obj.Spec.PoolRefs, 1)
		require.EqualValues(t, pool.Name, obj.Spec.PoolRefs[0].Name)
		require.NotNil(t, obj.Spec.Priority)
		priorities[obj.Name] = *obj.Spec.Priority
		t.Logf("InferenceObjective %s: priority=%d pool=%s", obj.Name, *obj.Spec.Priority, pool.Name)
	}
	require.Equal(t, map[string]int32{"chat": 10, "agent": 0, "batch": -10}, priorities)
}
