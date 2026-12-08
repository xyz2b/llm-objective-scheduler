package main

import (
	"fmt"
	"os"

	"github.com/llm-d/llm-d-router/cmd/epp/runner"
	ctrl "sigs.k8s.io/controller-runtime"

	"llm-objective-scheduler/epp_plugins/pkg/plugins"
)

func main() {
	plugins.RegisterAll()
	if err := runner.NewRunner().WithExecutableName("epp-objective").Run(ctrl.SetupSignalHandler()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
