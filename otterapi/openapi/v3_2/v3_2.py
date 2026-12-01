"""Object models shared by OpenAPI 3.1 and 3.2 documents.

3.2 only *adds* to 3.1 (``query`` and ``additionalOperations`` on path items,
tag nesting, ``$self``, sequential media types, the device-authorization flow,
...), so a single set of models parses both. Only the root differs:
:class:`OpenAPI` here accepts ``3.2.x`` documents and
:class:`otterapi.openapi.v3_1.OpenAPI` accepts ``3.1.x`` ones and upgrades them
to this model. The fields mirror the official meta-schema shipped next to this
module as ``spec.json``.
"""

from __future__ import annotations

from collections.abc import Iterator
from enum import Enum
from typing import Annotated, Any, ClassVar, Literal, Union

from pydantic import (
    AnyUrl,
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    RootModel,
    StringConstraints,
    field_validator,
    model_validator,
)

from .._lenient import LenientRefModel
from ..constants import HTTP_METHODS


class Reference(BaseModel):
    """Reference object."""

    ref: str = Field(..., alias='$ref')
    summary: str | None = None
    description: str | None = None


class Contact(LenientRefModel):
    """Contact information for the API."""

    model_config = ConfigDict(extra='allow')

    name: str | None = None
    url: str | None = None
    email: str | None = None


class License(LenientRefModel):
    """License information for the API."""

    model_config = ConfigDict(extra='allow')

    name: str
    identifier: str | None = None
    url: str | None = None


class ServerVariable(LenientRefModel):
    """Server variable for URL templating."""

    model_config = ConfigDict(extra='allow')

    enum: list[str] | None = None
    default: str
    description: str | None = None


class Type(Enum):
    """JSON Schema types."""

    array = 'array'
    boolean = 'boolean'
    integer = 'integer'
    number = 'number'
    object = 'object'
    string = 'string'
    null = 'null'


class Discriminator(BaseModel):
    """Discriminator for polymorphism."""

    # Optional since 3.2, when ``defaultMapping`` names the fallback schema.
    propertyName: str | None = None
    mapping: dict[str, str] | None = None
    defaultMapping: str | None = None


class XML(LenientRefModel):
    """XML representation metadata."""

    model_config = ConfigDict(extra='allow')

    name: str | None = None
    namespace: AnyUrl | None = None
    prefix: str | None = None
    nodeType: Literal['element', 'attribute', 'text', 'cdata', 'none'] | None = None
    attribute: bool | None = False
    wrapped: bool | None = False


class Example(LenientRefModel):
    """Example object."""

    model_config = ConfigDict(extra='allow')

    summary: str | None = None
    description: str | None = None
    value: Any | None = None
    dataValue: Any | None = None
    serializedValue: str | None = None
    externalValue: str | None = None


class ParameterLocation(Enum):
    path = 'path'
    query = 'query'
    querystring = 'querystring'
    header = 'header'
    cookie = 'cookie'


class ParameterStyle(Enum):
    matrix = 'matrix'
    label = 'label'
    simple = 'simple'
    form = 'form'
    spaceDelimited = 'spaceDelimited'
    pipeDelimited = 'pipeDelimited'
    deepObject = 'deepObject'
    cookie = 'cookie'


class SecurityRequirement(RootModel[dict[str, list[str]]]):
    """Security requirement object."""

    root: dict[str, list[str]]


class ExternalDocumentation(LenientRefModel):
    """External documentation reference."""

    model_config = ConfigDict(extra='allow')

    description: str | None = None
    url: str


class PathParameter(BaseModel):
    """Path parameter definition."""

    in_: Literal['path'] | None = Field(None, alias='in')
    style: ParameterStyle | None = ParameterStyle.simple
    required: Literal[True]


class QueryParameter(BaseModel):
    """Query parameter definition."""

    in_: Literal['query'] | None = Field(None, alias='in')
    style: ParameterStyle | None = ParameterStyle.form


class HeaderParameter(BaseModel):
    """Header parameter definition."""

    in_: Literal['header'] | None = Field(None, alias='in')
    style: ParameterStyle | None = ParameterStyle.simple


class CookieParameter(BaseModel):
    """Cookie parameter definition."""

    in_: Literal['cookie'] | None = Field(None, alias='in')
    style: ParameterStyle | None = ParameterStyle.form


class SecuritySchemeType(Enum):
    apiKey = 'apiKey'
    http = 'http'
    mutualTLS = 'mutualTLS'
    oauth2 = 'oauth2'
    openIdConnect = 'openIdConnect'


class _SecuritySchemeBase(LenientRefModel):
    """Fields every security scheme shares.

    The concrete schemes are told apart inside :class:`SecurityScheme` by the
    fields they declare, so an unknown key must fail the branch rather than be
    stripped, and ``type`` must match the scheme the class models.
    """

    model_config = ConfigDict(extra='allow', populate_by_name=True)

    LENIENT_STRIPPABLE: ClassVar[bool] = False
    SCHEME_TYPE: ClassVar[SecuritySchemeType]

    type: SecuritySchemeType
    description: str | None = None
    deprecated: bool | None = False

    @field_validator('type')
    @classmethod
    def _matches_scheme(cls, value: SecuritySchemeType) -> SecuritySchemeType:
        if value is not cls.SCHEME_TYPE:
            raise ValueError(f'{cls.__name__} requires type {cls.SCHEME_TYPE.value!r}')
        return value


class APIKeySecurityScheme(_SecuritySchemeBase):
    """API Key security scheme."""

    SCHEME_TYPE: ClassVar[SecuritySchemeType] = SecuritySchemeType.apiKey

    name: str
    in_: ParameterLocation = Field(..., alias='in')


class HTTPSecurityScheme(_SecuritySchemeBase):
    """HTTP security scheme."""

    SCHEME_TYPE: ClassVar[SecuritySchemeType] = SecuritySchemeType.http

    scheme: str
    bearerFormat: str | None = None


class MutualTLSSecurityScheme(_SecuritySchemeBase):
    """Mutual TLS security scheme."""

    SCHEME_TYPE: ClassVar[SecuritySchemeType] = SecuritySchemeType.mutualTLS


class OpenIdConnectSecurityScheme(_SecuritySchemeBase):
    """OpenID Connect security scheme."""

    SCHEME_TYPE: ClassVar[SecuritySchemeType] = SecuritySchemeType.openIdConnect

    openIdConnectUrl: str


class ImplicitOAuthFlow(LenientRefModel):
    """OAuth2 implicit flow."""

    model_config = ConfigDict(extra='allow')

    authorizationUrl: str
    refreshUrl: str | None = None
    scopes: dict[str, str]


class PasswordOAuthFlow(LenientRefModel):
    """OAuth2 password flow."""

    model_config = ConfigDict(extra='allow')

    tokenUrl: str
    refreshUrl: str | None = None
    scopes: dict[str, str]


class ClientCredentialsFlow(LenientRefModel):
    """OAuth2 client credentials flow."""

    model_config = ConfigDict(extra='allow')

    tokenUrl: str
    refreshUrl: str | None = None
    scopes: dict[str, str]


class AuthorizationCodeOAuthFlow(LenientRefModel):
    """OAuth2 authorization code flow."""

    model_config = ConfigDict(extra='allow')

    authorizationUrl: str
    tokenUrl: str
    refreshUrl: str | None = None
    scopes: dict[str, str]


class DeviceAuthorizationOAuthFlow(LenientRefModel):
    """OAuth2 device authorization flow (RFC 8628, new in 3.2)."""

    model_config = ConfigDict(extra='allow')

    deviceAuthorizationUrl: str
    tokenUrl: str
    refreshUrl: str | None = None
    scopes: dict[str, str]


class Callback(RootModel[dict[str, Union['PathItem', 'Reference']]]):
    """Callback object: runtime expression -> Path Item."""

    root: dict[str, PathItem | Reference]

    @model_validator(mode='before')
    @classmethod
    def _drop_extensions(cls, data: Any) -> Any:
        # A root model has nowhere to keep ``x-*`` extensions, and nothing
        # reads them on a callback, so they are dropped rather than validated
        # as Path Items.
        if isinstance(data, dict):
            return {
                key: value
                for key, value in data.items()
                if not (isinstance(key, str) and key.startswith('x-'))
            }
        return data


class Info(LenientRefModel):
    """API metadata."""

    model_config = ConfigDict(extra='allow')

    title: str
    summary: str | None = None
    description: str | None = None
    termsOfService: str | None = None
    contact: Contact | None = None
    license: License | None = None
    version: str


class Server(LenientRefModel):
    """Server object."""

    model_config = ConfigDict(extra='allow')

    url: str
    name: str | None = None
    description: str | None = None
    variables: dict[str, ServerVariable] | None = None


class Schema(LenientRefModel):
    """Schema object: JSON Schema 2020-12 plus the OpenAPI vocabulary.

    Declares the 2020-12 core, applicator, validation, content and
    unevaluated keywords so strict parsing accepts any valid 3.1/3.2 schema.
    Codegen reads only some of them; the rest are parsed and kept.
    """

    model_config = ConfigDict(extra='allow')

    # Core vocabulary
    id_: str | None = Field(None, alias='$id')
    schema_dialect: str | None = Field(None, alias='$schema')
    anchor: str | None = Field(None, alias='$anchor')
    dynamicAnchor: str | None = Field(None, alias='$dynamicAnchor')
    dynamicRef: str | None = Field(None, alias='$dynamicRef')
    vocabulary: dict[str, bool] | None = Field(None, alias='$vocabulary')
    comment: str | None = Field(None, alias='$comment')
    defs: dict[str, Schema | Reference | bool] | None = Field(None, alias='$defs')
    # Draft-07 predecessor of ``$defs``; still common in 3.1 specs (codat).
    definitions: dict[str, Schema | Reference | bool] | None = None

    # Validation vocabulary
    title: str | None = None
    multipleOf: PositiveFloat | None = None
    maximum: float | None = None
    exclusiveMaximum: float | None = None
    minimum: float | None = None
    exclusiveMinimum: float | None = None
    maxLength: Annotated[int, Field(ge=0)] | None = None
    minLength: Annotated[int, Field(ge=0)] | None = 0
    pattern: str | None = None
    maxItems: Annotated[int, Field(ge=0)] | None = None
    minItems: Annotated[int, Field(ge=0)] | None = 0
    uniqueItems: bool | None = False
    maxContains: Annotated[int, Field(ge=0)] | None = None
    minContains: Annotated[int, Field(ge=0)] | None = None
    maxProperties: Annotated[int, Field(ge=0)] | None = None
    minProperties: Annotated[int, Field(ge=0)] | None = 0
    required: list[str] | None = None
    dependentRequired: dict[str, list[str]] | None = None
    enum: list[Any] | None = None
    const: Any | None = None

    # Type can be an array for nullable types
    type: Type | list[Type] | None = None

    # Composition keywords
    not_: Schema | Reference | bool | None = Field(None, alias='not')
    allOf: list[Schema | Reference | bool] | None = None
    oneOf: list[Schema | Reference | bool] | None = None
    anyOf: list[Schema | Reference | bool] | None = None

    # Conditional keywords
    if_: Schema | Reference | bool | None = Field(None, alias='if')
    then: Schema | Reference | bool | None = None
    else_: Schema | Reference | bool | None = Field(None, alias='else')
    dependentSchemas: dict[str, Schema | Reference | bool] | None = None

    # Array keywords
    items: Schema | Reference | bool | None = None
    prefixItems: list[Schema | Reference | bool] | None = None
    contains: Schema | Reference | bool | None = None
    unevaluatedItems: Schema | Reference | bool | None = None

    # Object keywords
    properties: dict[str, Schema | Reference | bool] | None = None
    additionalProperties: Schema | Reference | bool | None = True
    patternProperties: dict[str, Schema | Reference | bool] | None = None
    propertyNames: Schema | Reference | bool | None = None
    unevaluatedProperties: Schema | Reference | bool | None = None

    # String and content keywords
    format: str | None = None
    contentMediaType: str | None = None
    contentEncoding: str | None = None
    contentSchema: Schema | Reference | bool | None = None

    # Metadata
    description: str | None = None
    default: Any | None = None

    # OpenAPI-specific keywords
    discriminator: Discriminator | None = None
    readOnly: bool | None = False
    writeOnly: bool | None = False
    example: Any | None = None
    examples: list[Any] | None = None
    externalDocs: ExternalDocumentation | None = None
    deprecated: bool | None = False
    xml: XML | None = None


class Tag(LenientRefModel):
    """Tag for API operations."""

    model_config = ConfigDict(extra='allow')

    name: str
    summary: str | None = None
    description: str | None = None
    externalDocs: ExternalDocumentation | None = None
    # Since 3.2: ``parent`` nests this tag under another tag by name, and
    # ``kind`` is a free-form category such as ``nav``.
    parent: str | None = None
    kind: str | None = None


class OAuthFlows(LenientRefModel):
    """OAuth2 flows configuration."""

    model_config = ConfigDict(extra='allow')

    implicit: ImplicitOAuthFlow | None = None
    password: PasswordOAuthFlow | None = None
    clientCredentials: ClientCredentialsFlow | None = None
    authorizationCode: AuthorizationCodeOAuthFlow | None = None
    deviceAuthorization: DeviceAuthorizationOAuthFlow | None = None


class Link(LenientRefModel):
    """Link object for response links."""

    model_config = ConfigDict(extra='allow')

    operationId: str | None = None
    operationRef: str | None = None
    parameters: dict[str, Any] | None = None
    requestBody: Any | None = None
    description: str | None = None
    server: Server | None = None


class OAuth2SecurityScheme(_SecuritySchemeBase):
    """OAuth2 security scheme."""

    SCHEME_TYPE: ClassVar[SecuritySchemeType] = SecuritySchemeType.oauth2

    flows: OAuthFlows
    oauth2MetadataUrl: str | None = None


class SecurityScheme(
    RootModel[
        APIKeySecurityScheme
        | HTTPSecurityScheme
        | MutualTLSSecurityScheme
        | OAuth2SecurityScheme
        | OpenIdConnectSecurityScheme
    ]
):
    """Security scheme union."""

    root: (
        APIKeySecurityScheme
        | HTTPSecurityScheme
        | MutualTLSSecurityScheme
        | OAuth2SecurityScheme
        | OpenIdConnectSecurityScheme
    )


class Components(LenientRefModel):
    """Components object for reusable definitions."""

    model_config = ConfigDict(extra='allow')

    schemas: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Schema | Reference | bool,
        ]
        | None
    ) = None
    responses: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Response,
        ]
        | None
    ) = None
    parameters: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Parameter,
        ]
        | None
    ) = None
    examples: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Example,
        ]
        | None
    ) = None
    requestBodies: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | RequestBody,
        ]
        | None
    ) = None
    headers: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Header,
        ]
        | None
    ) = None
    securitySchemes: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | SecurityScheme,
        ]
        | None
    ) = None
    links: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Link,
        ]
        | None
    ) = None
    callbacks: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | Callback,
        ]
        | None
    ) = None
    pathItems: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | PathItem,
        ]
        | None
    ) = None
    mediaTypes: (
        dict[
            Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9\.\-_]+$')],
            Reference | MediaType,
        ]
        | None
    ) = None


class Response(LenientRefModel):
    """Response object."""

    model_config = ConfigDict(extra='allow')

    summary: str | None = None
    # Optional since 3.2.
    description: str | None = None
    headers: dict[str, Header | Reference] | None = None
    content: dict[str, MediaType] | None = None
    links: dict[str, Link | Reference] | None = None


class MediaType(LenientRefModel):
    """Media type object."""

    model_config = ConfigDict(extra='allow')

    description: str | None = None
    schema_: Schema | Reference | bool | None = Field(None, alias='schema')
    # Since 3.2: the schema of each item of a sequential media type
    # (``application/jsonl``, ``text/event-stream``, ``multipart/mixed``, ...).
    itemSchema: Schema | Reference | bool | None = None
    example: Any | None = None
    examples: dict[str, Example | Reference] | None = None
    encoding: dict[str, Encoding] | None = None
    prefixEncoding: list[Encoding] | None = None
    itemEncoding: Encoding | None = None


class Header(LenientRefModel):
    """Header object."""

    model_config = ConfigDict(extra='allow')

    description: str | None = None
    required: bool | None = False
    deprecated: bool | None = False
    allowEmptyValue: bool | None = False
    style: ParameterStyle | None = ParameterStyle.simple
    explode: bool | None = None
    allowReserved: bool | None = False
    schema_: Schema | Reference | bool | None = Field(None, alias='schema')
    content: dict[str, MediaType] | None = None
    example: Any | None = None
    examples: dict[str, Example | Reference] | None = None

    @field_validator('style', mode='before')
    @classmethod
    def _coerce_style(cls, v: Any) -> Any:
        if v is None or isinstance(v, ParameterStyle):
            return v
        try:
            return ParameterStyle(v)
        except (ValueError, KeyError):
            return None


class Paths(RootModel[dict[str, 'PathItem']]):
    """Paths object.

    Keys should be path templates (starting with /) or extensions (starting with x-).
    """

    root: dict[str, PathItem]


class PathItem(LenientRefModel):
    """Path item object."""

    model_config = ConfigDict(extra='allow')

    field_ref: str | None = Field(None, alias='$ref')
    summary: str | None = None
    description: str | None = None
    get: Operation | None = None
    put: Operation | None = None
    post: Operation | None = None
    delete: Operation | None = None
    options: Operation | None = None
    head: Operation | None = None
    patch: Operation | None = None
    trace: Operation | None = None
    query: Operation | None = None
    # Since 3.2: any other method, keyed by its exact name (``LINK``, ...).
    additionalOperations: dict[str, Operation] | None = None
    servers: list[Server] | None = None
    parameters: list[Parameter | Reference] | None = None

    @field_validator('additionalOperations')
    @classmethod
    def _no_fixed_methods(
        cls, value: dict[str, Operation] | None
    ) -> dict[str, Operation] | None:
        # The fixed fields own these methods; repeating one here would yield a
        # second operation for the same method and path.
        clashing = sorted(m for m in value or {} if m.lower() in HTTP_METHODS)
        if clashing:
            raise ValueError(
                f'additionalOperations must not redefine {", ".join(clashing)}; '
                'use the path item field of the same name'
            )
        return value

    def operations(self) -> Iterator[tuple[str, Operation]]:
        """Yield ``(method, operation)`` for every operation on this path.

        Covers the fixed method fields and ``additionalOperations``. Methods
        are lower-cased, the convention the rest of codegen uses; HTTP clients
        upper-case them on the wire.
        """
        for method in HTTP_METHODS:
            operation = getattr(self, method)
            if operation is not None:
                yield method, operation
        for method, operation in (self.additionalOperations or {}).items():
            yield method.lower(), operation


class Operation(LenientRefModel):
    """Operation object."""

    model_config = ConfigDict(extra='allow')

    tags: list[str] | None = None
    summary: str | None = None
    description: str | None = None
    externalDocs: ExternalDocumentation | None = None
    operationId: str | None = None
    parameters: list[Parameter | Reference] | None = None
    requestBody: RequestBody | Reference | None = None
    responses: Responses | None = None
    callbacks: dict[str, Callback | Reference] | None = None
    deprecated: bool | None = False
    security: list[SecurityRequirement] | None = None
    servers: list[Server] | None = None


class Responses(RootModel[dict[str, Response | Reference]]):
    pass


class Parameter(LenientRefModel):
    """Parameter object."""

    model_config = ConfigDict(extra='allow')

    name: str
    in_: str = Field(..., alias='in')
    description: str | None = None
    required: bool | None = False
    deprecated: bool | None = False
    allowEmptyValue: bool | None = False
    style: str | None = None
    explode: bool | None = None
    allowReserved: bool | None = False
    schema_: Schema | Reference | bool | None = Field(None, alias='schema')
    content: dict[str, MediaType] | None = None
    example: Any | None = None
    examples: dict[str, Example | Reference] | None = None


class RequestBody(LenientRefModel):
    """Request body object."""

    model_config = ConfigDict(extra='allow')

    description: str | None = None
    content: dict[str, MediaType]
    required: bool | None = False


class Encoding(LenientRefModel):
    """Encoding object."""

    model_config = ConfigDict(extra='allow')

    contentType: str | None = None
    headers: dict[str, Header | Reference] | None = None
    style: ParameterStyle | None = None
    explode: bool | None = None
    allowReserved: bool | None = False
    # Since 3.2: nested encodings for multipart parts.
    encoding: dict[str, Encoding] | None = None
    prefixEncoding: list[Encoding] | None = None
    itemEncoding: Encoding | None = None


class Webhook(RootModel[dict[str, Union['PathItem', Reference]]]):
    """Webhook object."""

    root: dict[str, PathItem | Reference]


class DocumentRoot(LenientRefModel):
    """Root fields shared by OpenAPI 3.1 and 3.2 documents."""

    model_config = ConfigDict(extra='allow')

    info: Info
    servers: list[Server] | None = None
    paths: Paths | None = None
    webhooks: dict[str, PathItem | Reference] | None = None
    components: Components | None = None
    security: list[SecurityRequirement] | None = None
    tags: list[Tag] | None = None
    externalDocs: ExternalDocumentation | None = None


class OpenAPI(DocumentRoot):
    """OpenAPI 3.2 root document."""

    openapi: Annotated[str, StringConstraints(pattern=r'^3\.2\.\d+(-.+)?$')]
    # The document's own URI, the base for resolving relative references.
    self_: str | None = Field(None, alias='$self')
    jsonSchemaDialect: str | None = 'https://spec.openapis.org/oas/3.2/dialect/base'


# Rebuild models to resolve forward references
Schema.model_rebuild()
OpenAPI.model_rebuild()
Components.model_rebuild()
Response.model_rebuild()
MediaType.model_rebuild()
Paths.model_rebuild()
PathItem.model_rebuild()
Operation.model_rebuild()
Parameter.model_rebuild()
Header.model_rebuild()
Webhook.model_rebuild()
Callback.model_rebuild()
