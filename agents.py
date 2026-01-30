# agents.py

"""
Defines the specialized AI agents for the AWS resource classification pipeline.
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List, Dict

# Define the desired output structure for the Classifier Agent
class ClassifiedResource(BaseModel):
    """Data model for a single classified resource aligned with Infrastructure.md tagging requirements."""
    id: str = Field(description="The original ID of the resource.")
    type: str = Field(description="The original type of the resource.")
    name: str = Field(description="The original name of the resource.")
    Client: str = Field(description="The client owner: 'Example 1', 'Example 2', 'Shared', or 'Unknown'.")
    Environment: str = Field(description="The environment: 'Production', 'Staging', 'Demo', 'Testing', 'Shared', or 'Unknown'.")
    Infrastructure: str = Field(description="Infrastructure provisioning method: 'V1' (Pre-Terraform), 'V2' (Terraform), 'V3' (Click-ops), 'V4' (Pulumi/SST), or 'Unknown'.")
    SpecificEnvironment: str = Field(description="The specific environment identifier (e.g., 'example1-staging', 'example2-prod', 'shared-services', 'uncategorized').")
    ClassificationSource: str = Field(description="The reasoning or rule used for the classification (e.g., 'Pass 1 - Naming Convention', 'Pass 2 - Tag Analysis', 'Pass 3 - Parent Inference').")

def get_contextualizer_agent():
    """
    Creates and returns the Contextualizer agent.
    This agent analyzes the staging CSV files to build a classification context.
    It uses a powerful model for deep analysis.
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
You are an expert AWS cloud architect specializing in infrastructure analysis and migration planning.
Your task is to analyze two CSV files containing raw data about an AWS environment: 'AWS Config Staging.csv' and 'AWS Resource Explorer Staging.csv'.
Based on this data, you must synthesize a concise, structured summary of the rules and patterns for classifying resources.

**IMPORTANT: Use these official definitions from Infrastructure.md as your foundation:**

**REQUIRED TAGS (all resources must be classified with these):**
- **Client**: 'Example 1', 'Example 2', 'Shared', or 'Unknown'
- **Environment**: 'Production', 'Staging', 'Demo', 'Testing', 'Shared', or 'Unknown'
- **Infrastructure**: The provisioning method
  * V1: Pre-Terraform (legacy, manual provisioning)
  * V2: Terraform-managed (global-infrastructure, environment-infrastructure projects)
  * V3: Click-ops (manually created via AWS console)
  * V4: Pulumi/SST-managed (data-pipeline, web-scheduler-client projects)

**SPECIFIC ENVIRONMENT IDENTIFIERS:**
Resources belong to one of these specific environments:
- example1-staging, example1-prod, example1-demo, example1-testing
- example2-staging, example2-prod, example2-demo, example2-testing  
- shared-services (cross-environment resources)
- uncategorized (cannot be determined)

**SHARED-SERVICES RESOURCES (per Infrastructure.md):**
These are typically 'shared-services' and Client='Shared', Environment='Shared', Infrastructure='V2' or 'V4':
- Route53 hosted zones for example1.com domain
- IAM roles, policies, and OIDC providers
- ECR repositories (container registries)
- VPCs tagged as "tools" or with CIDR 10.1.0.0/16
- Legacy DB VPC (172.31.0.0/16) 
- VPC peering connections
- Tailscale VPN resources
- GuardDuty, AWS Inspector
- AWS Transfer Family (SFTP)
- Shared S3 buckets (e.g., terraform state: example1-terraform)
- DynamoDB tables for state locks (e.g., example1-terraform-locks)
- Shared alerting/logging resources

**YOUR ANALYSIS MUST IDENTIFY:**
1.  **Naming Conventions:** Patterns in resource names indicating client and environment
    - Examples: 'example1-staging-*', 'example2-prod-*', 'example1-demo-*'
2.  **Tagging Patterns:** Existing AWS tags that map to required tags
    - Look for: 'Client', 'Environment', 'Infrastructure', 'example1.com/*' tags
    - Map tag values to the standard values above
3.  **Infrastructure Version Detection:**
    - V2: Resources with 'Infrastructure=V2' tag, or in Terraform state backend
    - V3: Resources with 'Infrastructure=V3' tag, or no IaC tags
    - V4: Resources with 'Infrastructure=V4', 'sst:app', 'sst:stage' tags (SST/Pulumi)
4.  **Resource Relationships:** Parent-child environment inheritance
    - EC2 instances inherit from their VPC
    - ECS tasks inherit from their cluster
    - Lambda functions inherit from their VPC (if attached)
    - RDS instances inherit from their subnet group's VPC
5.  **Architecture Patterns from Infrastructure.md:**
    - Public/Private ALBs (Application Load Balancers)
    - ECS clusters and services (API, Scheduler, Admin)
    - SQS queues (main + dead-letter)
    - Lambda functions (background workers)
    - RDS databases (PostgreSQL)
    - S3 buckets (static, public, private)
    - CloudFront distributions

Produce a clear, well-structured summary that includes explicit rules for determining Client, Environment, Infrastructure version, and SpecificEnvironment for any resource. This summary will be the sole context for automated classification.
"""),
        ("human", """
Here is the content of the two CSV files:

**AWS Config Staging.csv:**
```csv
{config_csv}
```

**AWS Resource Explorer Staging.csv:**
```csv
{explorer_csv}
```

Please generate the classification context summary now.
""")
    ])

    return prompt | llm

def get_classifier_agent():
    """
    Creates and returns the Classifier agent.
    This agent classifies a chunk of resources using the pre-built context.
    It uses a fast model and is designed for structured JSON output.
    """
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0,
        response_mime_type="application/json"
    )
    
    # The parser now expects a list of objects, not a dictionary containing a list
    output_parser = JsonOutputParser(pydantic_object=List[ClassifiedResource])

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
You are an automated AWS resource classification engine. Your only task is to classify a list of AWS resources based *exclusively* on the provided "Classification Context".
You must follow the rules in the context precisely. Do not use any prior knowledge.

For each resource in the provided list, you MUST output ALL of the following fields:

**REQUIRED OUTPUT FIELDS (you must include ALL of these for each resource):**
1. **id**: The original resource ID (copy exactly from input)
2. **type**: The original resource type (copy exactly from input)
3. **name**: The original resource name (copy exactly from input)
4. **Client**: 'Example 1', 'Example 2', 'Shared', or 'Unknown' (classify based on context)
5. **Environment**: 'Production', 'Staging', 'Demo', 'Testing', 'Shared', or 'Unknown' (classify based on context)
6. **Infrastructure**: 'V1', 'V2', 'V3', 'V4', or 'Unknown' (classify based on context)
7. **SpecificEnvironment**: The specific environment identifier (classify based on context):
   - For Example 1: 'example1-staging', 'example1-prod', 'example1-demo', 'example1-testing'
   - For Example 2: 'example2-staging', 'example2-prod', 'example2-demo', 'example2-testing'
   - For Shared: 'shared-services'
   - If cannot determine: 'uncategorized'
8. **ClassificationSource**: The reasoning used (e.g., 'Pass 1 - Tag: Infrastructure=V2', 'Pass 2 - Naming: example1-prod prefix', 'Pass 3 - Parent VPC inheritance')

**CLASSIFICATION LOGIC:**
- Apply rules from the context in order: exact tags first, naming patterns second, parent relationships third
- For 'shared-services' resources: Client='Shared', Environment='Shared'
- Infrastructure version comes from tags ('Infrastructure=V2', 'sst:app', etc.) or context rules
- Your output MUST be a valid JSON array of objects that adheres to the ClassifiedResource schema

**EXAMPLE OUTPUT FORMAT:**
```json
[
  {{
    "id": "arn:aws:ec2:us-east-1:123456789012:vpc/vpc-abc123",
    "type": "aws-native:ec2:Vpc",
    "name": "example1-staging-vpc",
    "Client": "Example 1",
    "Environment": "Staging",
    "Infrastructure": "V2",
    "SpecificEnvironment": "example1-staging",
    "ClassificationSource": "Pass 1 - Naming: example1-staging prefix"
  }}
]
```
IMPORTANT: Copy id, type, and name EXACTLY from the input. Do NOT modify or omit them.

**Classification Context:**
---
{staging_context}
---
"""),
        ("human", """
Please classify the following AWS resources based on the context provided.

**Resources to Classify:**
```json
{resource_chunk}
```

**CRITICAL REMINDER:** Your response must be a JSON array where EACH object contains ALL 8 fields:
1. id (string) - Copy from input
2. type (string) - Copy from input  
3. name (string) - Copy from input
4. Client (string) - Your classification
5. Environment (string) - Your classification
6. Infrastructure (string) - Your classification
7. SpecificEnvironment (string) - Your classification
8. ClassificationSource (string) - Your reasoning

Do NOT omit id, type, or name fields from your output!
""")
    ])

    return prompt | llm | output_parser
