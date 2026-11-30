#!groovy

@Library('katsdpjenkins@install_pinned_ng') _
katsdp.killOldJobs()

katsdp.setDependencies([
    'ska-sa/katsdpdockerbase/install_pinned_ng',
    'ska-sa/katpoint/master',
    'ska-sa/katdal/master',
    'ska-sa/katsdpsigproc/install_pinned_ng',
    'ska-sa/katsdpcalproc/main',
    'ska-sa/katsdpservices/master',
    'ska-sa/katsdptelstate/master'])
katsdp.standardBuild(
    docker_venv: true,
    push_external: true,
    katsdpdockerbase_ref: 'refs/heads/install_pinned_ng')
katsdp.mail('sdpdev+katsdpcal@ska.ac.za')
