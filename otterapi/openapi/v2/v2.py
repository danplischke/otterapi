"""Pydantic V2 models for Swagger/OpenAPI 2.0 specification.

Based on the JSON Schema at: http://swagger.io/v2/schema.json

Usage Example:
-------------

    from otterapi.openapi.v2 import Swagger
    import json

    # Load a Swagger 2.0 document
    with open('swagger.json') as f:
        swagger_dict = json.load(f)

    # Parse and validate
    spec = Swagger(**swagger_dict)

    # Access the parsed data
    print(f"API: {spec.info.title} v{spec.info.version}")
    print(f"Host: {spec.host}")

    # Iterate over paths
    for path_name in spec.paths.root:
        path_item = spec.paths.root[path_name]
        if path_item.get:
            print(f"GET {path_name}: {path_item.get.summary}")

    # Export back to dict
    output = spec.model_dump(by_alias=True, exclude_none=True)

    # Create a new spec from scratch
    new_spec = Swagger(
        swagger="2.0",
        info={"title": "My API", "version": "1.0.0"},
        paths={
            "/users": {
                "get": {
                    "summary": "List users",
                    "responses": {
                        "200": {"description": "Success"}
                    }
                }
            }
        }
    )

Features:
---------
- Full Swagger 2.0 specification support
- Pydantic V2 validation
- Type hints for IDE support
- Vendor extensions (x-*) support
- Proper validation of path parameters (must be required)
- JSON reference ($ref) support
- All OAuth2 flows supported
"""

from enum import StrEnum
from typing import Any, ClassVar, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    RootModel,
    ValidationInfo,
    model_validator,
)

# Import OpenAPI 3.0 models for upgrade functionality
from otterapi.openapi._lenient import LenientRefModel
from otterapi.openapi.v3 import OpenAPI

# ============================================================================
# Enums
# ============================================================================


class SchemeType(StrEnum):
    """Transfer protocol schemes."""

    HTTP = 'http'
    HTTPS = 'https'
    WS = 'ws'
    WSS = 'wss'


class ParameterLocation(StrEnum):
    """Parameter location types."""

    QUERY = 'query'
    HEADER = 'header'
    PATH = 'path'
    FORM_DATA = 'formData'
    BODY = 'body'


class PrimitiveType(StrEnum):
    """Primitive types for non-body parameters."""

    STRING = 'string'
    NUMBER = 'number'
    INTEGER = 'integer'
    BOOLEAN = 'boolean'
    ARRAY = 'array'
    FILE = 'file'


class CollectionFormat(StrEnum):
    """Collection format for array parameters."""

    CSV = 'csv'
    SSV = 'ssv'
    TSV = 'tsv'
    PIPES = 'pipes'


class CollectionFormatWithMulti(StrEnum):
    """Collection format including multi for query/formData parameters."""

    CSV = 'csv'
    SSV = 'ssv'
    TSV = 'tsv'
    PIPES = 'pipes'
    MULTI = 'multi'


class SecuritySchemeType(StrEnum):
    """Security scheme types."""

    BASIC = 'basic'
    API_KEY = 'apiKey'
    OAUTH2 = 'oauth2'


class OAuth2Flow(StrEnum):
    """OAuth2 flow types."""

    IMPLICIT = 'implicit'
    PASSWORD = 'password'
    APPLICATION = 'application'
    ACCESS_CODE = 'accessCode'


class ApiKeyLocation(StrEnum):
    """API key location."""

    HEADER = 'header'
    QUERY = 'query'


# ============================================================================
# Helper Classes
# ============================================================================


_WARNING_TEMPLATES: dict[str, str] = {
    'oauth2_implicit': 'OAuth2 implicit flow restructured for OpenAPI 3.0',
    'oauth2_password': 'OAuth2 password flow restructured for OpenAPI 3.0',
    'oauth2_client_credentials': 'OAuth2 application flow converted to clientCredentials for OpenAPI 3.0',
    'oauth2_authorization_code': 'OAuth2 accessCode flow converted to authorizationCode for OpenAPI 3.0',
    'collection_format_multi': "collectionFormat 'multi' converted to style=form with explode=true",
    'collection_format_tsv': "collectionFormat 'tsv' has no direct equivalent in OpenAPI 3.0, using pipeDelimited",
    'file_upload_consumes': 'File upload parameter requires multipart/form-data content type',
    'inferred_response': 'Inferred 200 response schema from request body',
    'body_param_at_path': 'Body parameter found at path level, converting to inline requestBody',
}


# ============================================================================
# Base Models
# ============================================================================


class BaseModelWithVendorExtensions(BaseModel):
    """Base model that allows vendor extensions (x- fields)."""

    model_config = ConfigDict(extra='allow', populate_by_name=True)


class LenientModelWithVendorExtensions(LenientRefModel):
    """Swagger 2.0 lenient base: delegates unknown-field handling to :class:`LenientRefModel`."""

    model_config = ConfigDict(extra='allow', populate_by_name=True)


class UnionVariantModel(LenientModelWithVendorExtensions):
    """Lenient base for models resolved as members of a smart union.

    Their unexpected keys are how the correct variant is chosen (e.g. ``type``
    vs ``schema`` for parameters, or ``type``/``flow`` for security schemes), so
    they must raise -- never silently drop -- even in lenient mode. Otherwise a
    losing branch could strip a field a sibling variant legitimately owns, both
    corrupting union resolution and over-reporting dropped fields.
    """

    LENIENT_STRIPPABLE: ClassVar[bool] = False


class JsonReference(BaseModel):
    """JSON Reference object."""

    ref: str = Field(..., alias='$ref')

    model_config = ConfigDict(populate_by_name=True)


# ============================================================================
# Info Models
# ============================================================================


class Contact(BaseModelWithVendorExtensions):
    """Contact information for the API."""

    name: str | None = None
    url: HttpUrl | None = None
    email: str | None = None


class License(BaseModelWithVendorExtensions):
    """License information for the API."""

    name: str
    url: HttpUrl | None = None


class Info(BaseModelWithVendorExtensions):
    """General information about the API."""

    title: str
    version: str
    description: str | None = None
    terms_of_service: str | None = Field(None, alias='termsOfService')
    contact: Contact | None = None
    license: License | None = None


class ExternalDocs(BaseModelWithVendorExtensions):
    """External documentation reference."""

    url: HttpUrl
    description: str | None = None


class Tag(BaseModelWithVendorExtensions):
    """API tag for grouping operations."""

    name: str
    description: str | None = None
    external_docs: ExternalDocs | None = Field(None, alias='externalDocs')


# ============================================================================
# XML Model
# ============================================================================


class XML(BaseModelWithVendorExtensions):
    """XML representation metadata."""

    name: str | None = None
    namespace: str | None = None
    prefix: str | None = None
    attribute: bool = False
    wrapped: bool = False


# ============================================================================
# Schema Models
# ============================================================================


class Schema(BaseModelWithVendorExtensions):
    """JSON Schema object for Swagger 2.0.

    Note: This is a simplified version. Full schema validation is complex
    and may require recursive type definitions.
    """

    ref: str | None = Field(None, alias='$ref')
    format: str | None = None
    title: str | None = None
    description: str | None = None
    default: Any | None = None
    multiple_of: float | None = Field(None, alias='multipleOf', gt=0)
    maximum: float | None = None
    exclusive_maximum: bool | None = Field(None, alias='exclusiveMaximum')
    minimum: float | None = None
    exclusive_minimum: bool | None = Field(None, alias='exclusiveMinimum')
    max_length: int | None = Field(None, alias='maxLength', ge=0)
    min_length: int | None = Field(None, alias='minLength', ge=0)
    pattern: str | None = None
    max_items: int | None = Field(None, alias='maxItems', ge=0)
    min_items: int | None = Field(None, alias='minItems', ge=0)
    unique_items: bool | None = Field(None, alias='uniqueItems')
    max_properties: int | None = Field(None, alias='maxProperties', ge=0)
    min_properties: int | None = Field(None, alias='minProperties', ge=0)
    required: list[str] | None = None
    enum: list[Any] | None = None
    type: str | list[str] | None = None
    items: 'Schema | list[Schema] | None' = None
    all_of: list['Schema'] | None = Field(None, alias='allOf')
    properties: dict[str, 'Schema'] | None = None
    additional_properties: 'Schema | bool | None' = Field(
        None, alias='additionalProperties'
    )
    discriminator: str | None = None
    read_only: bool = Field(False, alias='readOnly')
    xml: XML | None = None
    external_docs: ExternalDocs | None = Field(None, alias='externalDocs')
    example: Any | None = None


class FileSchema(BaseModelWithVendorExtensions):
    """Schema for file uploads."""

    type: Literal['file']
    format: str | None = None
    title: str | None = None
    description: str | None = None
    default: Any | None = None
    required: list[str] | None = None
    read_only: bool = Field(False, alias='readOnly')
    external_docs: ExternalDocs | None = Field(None, alias='externalDocs')
    example: Any | None = None


# ============================================================================
# Parameter Models
# ============================================================================


class PrimitivesItems(BaseModelWithVendorExtensions):
    """Items object for primitive array parameters."""

    type: PrimitiveType | None = None
    format: str | None = None
    items: Optional['PrimitivesItems'] = None
    collection_format: CollectionFormat | None = Field(
        CollectionFormat.CSV, alias='collectionFormat'
    )
    default: Any | None = None
    maximum: float | None = None
    exclusive_maximum: bool | None = Field(None, alias='exclusiveMaximum')
    minimum: float | None = None
    exclusive_minimum: bool | None = Field(None, alias='exclusiveMinimum')
    max_length: int | None = Field(None, alias='maxLength', ge=0)
    min_length: int | None = Field(None, alias='minLength', ge=0)
    pattern: str | None = None
    max_items: int | None = Field(None, alias='maxItems', ge=0)
    min_items: int | None = Field(None, alias='minItems', ge=0)
    unique_items: bool | None = Field(None, alias='uniqueItems')
    enum: list[Any] | None = None
    multiple_of: float | None = Field(None, alias='multipleOf', gt=0)


class BaseParameterFields(UnionVariantModel):
    """Common fields for all parameter types."""

    name: str
    in_: ParameterLocation = Field(..., alias='in')
    description: str | None = None
    required: bool = False


class BodyParameter(BaseParameterFields):
    """Body parameter definition."""

    in_: Literal[ParameterLocation.BODY] = Field(ParameterLocation.BODY, alias='in')
    schema_: Schema = Field(..., alias='schema')
    required: bool = False


class NonBodyParameter(BaseParameterFields):
    """Non-body parameter (query, header, path, formData)."""

    in_: (
        Literal[ParameterLocation.QUERY]
        | Literal[ParameterLocation.HEADER]
        | Literal[ParameterLocation.PATH]
        | Literal[ParameterLocation.FORM_DATA]
    ) = Field(..., alias='in')
    type: PrimitiveType
    format: str | None = None
    allow_empty_value: bool | None = Field(None, alias='allowEmptyValue')
    items: PrimitivesItems | None = None
    collection_format: CollectionFormat | CollectionFormatWithMulti | None = Field(
        CollectionFormat.CSV, alias='collectionFormat'
    )
    default: Any | None = None
    maximum: float | None = None
    exclusive_maximum: bool | None = Field(None, alias='exclusiveMaximum')
    minimum: float | None = None
    exclusive_minimum: bool | None = Field(None, alias='exclusiveMinimum')
    max_length: int | None = Field(None, alias='maxLength', ge=0)
    min_length: int | None = Field(None, alias='minLength', ge=0)
    pattern: str | None = None
    max_items: int | None = Field(None, alias='maxItems', ge=0)
    min_items: int | None = Field(None, alias='minItems', ge=0)
    unique_items: bool | None = Field(None, alias='uniqueItems')
    enum: list[Any] | None = None
    multiple_of: float | None = Field(None, alias='multipleOf', gt=0)

    @model_validator(mode='after')
    def validate_path_required(self) -> 'NonBodyParameter':
        """Path parameters must be required."""
        if self.in_ == ParameterLocation.PATH and not self.required:
            raise ValueError('Path parameters must have required=True')
        return self


Parameter = BodyParameter | NonBodyParameter | JsonReference


# ============================================================================
# Response Models
# ============================================================================


class Header(BaseModelWithVendorExtensions):
    """Response header definition."""

    type: PrimitiveType
    format: str | None = None
    items: PrimitivesItems | None = None
    collection_format: CollectionFormat | None = Field(
        CollectionFormat.CSV, alias='collectionFormat'
    )
    default: Any | None = None
    maximum: float | None = None
    exclusive_maximum: bool | None = Field(None, alias='exclusiveMaximum')
    minimum: float | None = None
    exclusive_minimum: bool | None = Field(None, alias='exclusiveMinimum')
    max_length: int | None = Field(None, alias='maxLength', ge=0)
    min_length: int | None = Field(None, alias='minLength', ge=0)
    pattern: str | None = None
    max_items: int | None = Field(None, alias='maxItems', ge=0)
    min_items: int | None = Field(None, alias='minItems', ge=0)
    unique_items: bool | None = Field(None, alias='uniqueItems')
    enum: list[Any] | None = None
    multiple_of: float | None = Field(None, alias='multipleOf', gt=0)
    description: str | None = None


class Response(LenientModelWithVendorExtensions):
    """Response object."""

    description: str
    schema_: Schema | FileSchema | None = Field(None, alias='schema')
    headers: dict[str, Header] | None = None
    examples: dict[str, Any] | None = None


ResponseValue = Response | JsonReference


class Responses(BaseModelWithVendorExtensions):
    """Response definitions for an operation.

    Keys can be HTTP status codes (as strings) or "default".
    """

    model_config = ConfigDict(extra='allow', populate_by_name=True)

    def __getitem__(self, key: str) -> ResponseValue | None:
        """Allow dict-like access to response codes."""
        extra = self.__pydantic_extra__ or {}
        return extra.get(key) or getattr(self, key, None)

    @staticmethod
    def _validate_response_key(key: str) -> None:
        """Ensure a response map key is a 3-digit status code, 'default', or vendor extension."""
        if key.startswith('x-'):
            return
        if key == 'default' or (key.isdigit() and len(key) == 3):
            return
        raise ValueError(
            f"Response key must be a 3-digit status code or 'default', got: {key}"
        )

    @staticmethod
    def _convert_response_value(value: Any, context: Any = None) -> ResponseValue | Any:
        """Convert a raw mapping value into a Response or JsonReference object."""
        if not isinstance(value, dict):
            return value
        if '$ref' in value:
            return JsonReference.model_validate(value, context=context)
        return Response.model_validate(value, context=context)

    @model_validator(mode='before')
    @classmethod
    def validate_and_convert_responses(cls, data: Any, info: ValidationInfo) -> Any:
        """Validate response keys and convert to Response objects."""
        if not isinstance(data, dict):
            return data

        result = {}
        for key, value in data.items():
            cls._validate_response_key(key)
            result[key] = cls._convert_response_value(value, info.context)

        return result


# ============================================================================
# Operation Models
# ============================================================================


class Operation(LenientModelWithVendorExtensions):
    """Operation (HTTP method) on a path."""

    tags: list[str] | None = None
    summary: str | None = None
    description: str | None = None
    external_docs: ExternalDocs | None = Field(None, alias='externalDocs')
    operation_id: str | None = Field(None, alias='operationId')
    consumes: list[str] | None = None
    produces: list[str] | None = None
    parameters: list[Parameter] | None = None
    responses: Responses
    schemes: list[SchemeType] | None = None
    deprecated: bool = False
    security: list[dict[str, list[str]]] | None = None


class PathItem(LenientModelWithVendorExtensions):
    """Path item with operations."""

    ref: str | None = Field(None, alias='$ref')
    get: Operation | None = None
    put: Operation | None = None
    post: Operation | None = None
    delete: Operation | None = None
    options: Operation | None = None
    head: Operation | None = None
    patch: Operation | None = None
    parameters: list[Parameter] | None = None


class Paths(RootModel[dict[str, PathItem | Any]]):
    """Paths object containing all API paths.

    Keys must start with "/" (except vendor extensions starting with "x-").
    """

    @model_validator(mode='before')
    @classmethod
    def validate_and_convert_paths(cls, data: Any, info: ValidationInfo) -> Any:
        """Validate path keys and convert path items to PathItem objects."""
        if not isinstance(data, dict):
            return data

        result = {}
        for key, value in data.items():
            # Validate path keys
            if not key.startswith('x-') and not key.startswith('/'):
                raise ValueError(f"Path must start with '/', got: {key}")

            # Convert dict values to PathItem objects for paths
            if key.startswith('/') and isinstance(value, dict):
                result[key] = PathItem.model_validate(value, context=info.context)
            else:
                result[key] = value

        return result


# ============================================================================
# Security Models
# ============================================================================


class BasicAuthenticationSecurity(UnionVariantModel):
    """Basic authentication security scheme."""

    type: Literal[SecuritySchemeType.BASIC]
    description: str | None = None


class ApiKeySecurity(UnionVariantModel):
    """API key security scheme."""

    type: Literal[SecuritySchemeType.API_KEY]
    name: str
    in_: ApiKeyLocation = Field(..., alias='in')
    description: str | None = None


class OAuth2ImplicitSecurity(UnionVariantModel):
    """OAuth2 implicit flow security scheme."""

    type: Literal[SecuritySchemeType.OAUTH2]
    flow: Literal[OAuth2Flow.IMPLICIT]
    authorization_url: HttpUrl = Field(..., alias='authorizationUrl')
    scopes: dict[str, str] = {}
    description: str | None = None


class OAuth2PasswordSecurity(UnionVariantModel):
    """OAuth2 password flow security scheme."""

    type: Literal[SecuritySchemeType.OAUTH2]
    flow: Literal[OAuth2Flow.PASSWORD]
    token_url: HttpUrl = Field(..., alias='tokenUrl')
    scopes: dict[str, str] = {}
    description: str | None = None


class OAuth2ApplicationSecurity(UnionVariantModel):
    """OAuth2 application flow security scheme."""

    type: Literal[SecuritySchemeType.OAUTH2]
    flow: Literal[OAuth2Flow.APPLICATION]
    token_url: HttpUrl = Field(..., alias='tokenUrl')
    scopes: dict[str, str] = {}
    description: str | None = None


class OAuth2AccessCodeSecurity(UnionVariantModel):
    """OAuth2 access code flow security scheme."""

    type: Literal[SecuritySchemeType.OAUTH2]
    flow: Literal[OAuth2Flow.ACCESS_CODE]
    authorization_url: HttpUrl = Field(..., alias='authorizationUrl')
    token_url: HttpUrl = Field(..., alias='tokenUrl')
    scopes: dict[str, str] = {}
    description: str | None = None


SecurityScheme = (
    BasicAuthenticationSecurity
    | ApiKeySecurity
    | OAuth2ImplicitSecurity
    | OAuth2PasswordSecurity
    | OAuth2ApplicationSecurity
    | OAuth2AccessCodeSecurity
)


# ============================================================================
# Main Swagger Model
# ============================================================================


class Swagger(LenientModelWithVendorExtensions):
    """Root Swagger 2.0 specification object.

    This is the main model representing a complete Swagger/OpenAPI 2.0 document.
    """

    swagger: Literal['2.0']
    info: Info
    host: str | None = Field(None, pattern=r'^[^{}/ :\\]+(?::\d+)?$')
    base_path: str | None = Field(None, alias='basePath', pattern=r'^/')
    schemes: list[SchemeType] | None = None
    consumes: list[str] | None = None
    produces: list[str] | None = None
    paths: Paths
    definitions: dict[str, Schema] | None = None
    parameters: dict[str, Parameter] | None = None
    responses: dict[str, Response] | None = None
    security_definitions: dict[str, SecurityScheme] | None = Field(
        None, alias='securityDefinitions'
    )
    security: list[dict[str, list[str]]] | None = None
    tags: list[Tag] | None = None
    external_docs: ExternalDocs | None = Field(None, alias='externalDocs')

    def upgrade(self) -> tuple[OpenAPI, list[str]]:
        """Upgrade this Swagger 2.0 specification to OpenAPI 3.0.

        Returns:
            A tuple of (OpenAPI 3.0 model, list of warnings)
        """
        from otterapi.openapi.v2._upgrade import upgrade_v2_to_v3

        return upgrade_v2_to_v3(self)


# Update forward references for recursive models
Schema.model_rebuild()
PrimitivesItems.model_rebuild()
