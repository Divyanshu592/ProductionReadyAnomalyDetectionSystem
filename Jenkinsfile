pipeline {
    agent any

    environment {
        IMAGE_NAME = 'anomaly-detection'
        REGISTRY   = "${env.DOCKER_REGISTRY ?: 'local'}"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Build Docker image') {
            steps {
                script {
                    sh "docker build -t ${IMAGE_NAME}:${env.BUILD_NUMBER} ."
                    sh "docker tag ${IMAGE_NAME}:${env.BUILD_NUMBER} ${IMAGE_NAME}:latest"
                }
            }
        }

        stage('Test') {
            steps {
                sh """
                    docker run --rm \\
                        -e PYTHONPATH=/app \\
                        ${IMAGE_NAME}:${env.BUILD_NUMBER} \\
                        python -m pytest -q
                """
            }
        }

        stage('Deploy') {
            when {
                anyOf {
                    branch 'main'
                    branch 'master'
                }
            }
            steps {
                echo 'Deploy stage: push to registry or roll out to your orchestrator (Kubernetes/Compose).'
                script {
                    if (env.DOCKER_REGISTRY) {
                        sh """
                            docker tag ${IMAGE_NAME}:latest ${REGISTRY}/${IMAGE_NAME}:latest
                            docker push ${REGISTRY}/${IMAGE_NAME}:latest
                        """
                    } else {
                        echo 'DOCKER_REGISTRY not set — skipping remote push.'
                    }
                }
            }
        }
    }

    post {
        success {
            echo 'Pipeline completed successfully.'
        }
    }
}
