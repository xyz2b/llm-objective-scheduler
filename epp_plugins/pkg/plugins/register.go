package plugins

import (
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"

	"llm-objective-scheduler/epp_plugins/pkg/plugins/admitter"
	"llm-objective-scheduler/epp_plugins/pkg/plugins/classifier"
)

func RegisterAll() {
	fwkplugin.Register(classifier.PluginType, fwkplugin.StabilityBeta, classifier.Factory)
	fwkplugin.RegisterWithPluginDependencies(admitter.PluginType, fwkplugin.StabilityBeta, admitter.Factory, admitter.ConfigParser)
}
